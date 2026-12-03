// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Experimental adapter for a lowered HTTP request on the single-engine build.

use super::openai::json_response;
use super::preparation::PreparedRequest;
use crate::proxy::grpc::{GrpcResponse, Replies};
use crate::server::error::ApiError;
use axum::body::Body;
use axum::http::{header, HeaderValue, Response};
use axum::response::IntoResponse;
use bytes::Bytes;
use futures::{stream, StreamExt};
use sglang_api_types::api::v1::{
    generate_stream_item::Item, GenerateResponse, GenerateStreamError, GenerateStreamItem,
};
use sglang_processor::openai::{Reply, Responder};
use std::collections::{BTreeMap, BTreeSet};
use tonic::Status;

type Output = Result<GenerateResponse, GenerateStreamError>;

fn output(item: GenerateStreamItem) -> Result<Output, Status> {
    match item.item {
        Some(Item::Frame(frame)) => Ok(Ok(frame)),
        Some(Item::Error(error)) => Ok(Err(error)),
        None => Err(Status::data_loss("engine sent an empty Generate item")),
    }
}

fn terminal(frame: &GenerateResponse) -> bool {
    frame
        .meta_info
        .as_ref()
        .is_some_and(|meta| meta.finish_reason.is_some())
}

fn incomplete() -> Status {
    Status::data_loss("engine stream ended before all choices finished")
}

pub(super) async fn respond(
    request: &mut PreparedRequest,
    mut rpc: GrpcResponse,
    incremental: bool,
) -> Result<Response<Body>, ApiError> {
    if !rpc.status.is_success() {
        if let Some(item) = rpc.replies.next().await {
            if let Err(error) =
                output(item.map_err(ApiError::UpstreamGrpc)?).map_err(ApiError::UpstreamGrpc)?
            {
                return Ok(json_response(Responder::rejected(error)));
            }
        }
        return Err(ApiError::UpstreamStatus { status: rpc.status });
    }
    let responder = request.responder.take().expect("lowered HTTP request");
    if request.streaming {
        return Ok(streaming(responder, rpc.replies).await);
    }

    // Keep only the latest cumulative result or the merged deltas per choice.
    // The HTTP caller receives one result even though the gateway sees every frame.
    let mut choices = BTreeMap::<u32, GenerateResponse>::new();
    while let Some(item) = rpc.replies.next().await {
        let frame =
            match output(item.map_err(ApiError::UpstreamGrpc)?).map_err(ApiError::UpstreamGrpc)? {
                Ok(frame) => frame,
                Err(error) => return Ok(json_response(Responder::rejected(error))),
            };
        let prior = choices.entry(frame.index.unwrap_or(0)).or_default();
        if incremental {
            merge_delta(prior, frame);
        } else {
            *prior = frame;
        }
    }
    if choices.is_empty() || choices.values().any(|frame| !terminal(frame)) {
        return Err(ApiError::UpstreamGrpc(incomplete()));
    }
    let reply = responder
        .unary(choices.into_values().map(Ok).collect())
        .unwrap_or_else(|| Responder::malformed_output("text"));
    Ok(json_response(reply))
}

fn merge_delta(full: &mut GenerateResponse, mut frame: GenerateResponse) {
    full.text.push_str(&frame.text);
    if let Some(ids) = frame.output_ids {
        full.output_ids
            .get_or_insert_with(Default::default)
            .ids
            .extend(ids.ids);
    }
    // Prompt IDs, input logprobs and token counts describe the whole request.
    // Only text, output IDs, output logprobs and per-token hidden states are deltas.
    full.index = frame.index;
    if frame.prompt_token_ids.is_some() {
        full.prompt_token_ids = frame.prompt_token_ids;
    }
    if let Some(mut next) = frame.meta_info.take() {
        if let Some(mut prior) = full.meta_info.take() {
            // The prefill's input logprobs ride the first incremental frame.
            if next
                .input_token_logprobs
                .as_ref()
                .is_none_or(|items| items.entries.is_empty())
                && prior.input_token_logprobs.is_some()
            {
                next.input_token_logprobs = prior.input_token_logprobs;
            }
            if next.input_top_logprobs.is_empty() {
                next.input_top_logprobs = prior.input_top_logprobs;
            }
            if next.input_token_ids_logprobs.is_empty() {
                next.input_token_ids_logprobs = prior.input_token_ids_logprobs;
            }
            if next.cached_tokens_details.is_none() {
                next.cached_tokens_details = prior.cached_tokens_details;
            }
            if let Some(mut old) = prior.output_token_logprobs.take() {
                if let Some(delta) = next.output_token_logprobs.take() {
                    old.entries.extend(delta.entries);
                }
                next.output_token_logprobs = Some(old);
            }
            prior
                .output_top_logprobs
                .append(&mut next.output_top_logprobs);
            next.output_top_logprobs = prior.output_top_logprobs;
            prior
                .output_token_ids_logprobs
                .append(&mut next.output_token_ids_logprobs);
            next.output_token_ids_logprobs = prior.output_token_ids_logprobs;
            prior.hidden_states.append(&mut next.hidden_states);
            next.hidden_states = prior.hidden_states;
        }
        full.meta_info = Some(next);
    }
}

struct StreamState {
    engine: Replies,
    responder: Responder,
    open: BTreeSet<u32>,
    saw_output: bool,
    done: bool,
}

enum Failure {
    Engine(Status),
    OpenAi(Reply),
}

impl StreamState {
    async fn next(&mut self) -> Result<Option<Vec<String>>, Failure> {
        while !self.done {
            let events = if let Some(raw) = self.engine.next().await {
                let item = output(raw.map_err(Failure::Engine)?).map_err(Failure::Engine)?;
                if let Ok(frame) = &item {
                    let index = frame.index.unwrap_or(0);
                    if terminal(frame) {
                        self.open.remove(&index);
                    } else {
                        self.open.insert(index);
                    }
                }
                self.saw_output = true;
                let events = self.responder.stream_data(item).map_err(Failure::OpenAi)?;
                self.done = self.responder.done();
                events
            } else {
                self.done = true;
                if !self.saw_output || !self.open.is_empty() {
                    return Err(Failure::Engine(incomplete()));
                }
                self.responder.stream_end()
            };
            if !events.is_empty() {
                return Ok(Some(events));
            }
        }
        Ok(None)
    }
}

async fn streaming(responder: Responder, engine: Replies) -> Response<Body> {
    let mut state = StreamState {
        engine,
        responder,
        open: BTreeSet::new(),
        saw_output: false,
        done: false,
    };
    let first = match state.next().await {
        Err(Failure::Engine(status)) => return ApiError::UpstreamGrpc(status).into_response(),
        Err(Failure::OpenAi(reply)) => return json_response(reply),
        Ok(events) => events.unwrap_or_default(),
    };
    let remaining = stream::unfold(Some(state), |state| async {
        let mut state = state?;
        match state.next().await {
            Ok(Some(events)) => Some((
                events
                    .into_iter()
                    .map(|e| Ok(Bytes::from(e)))
                    .collect::<Vec<_>>(),
                Some(state),
            )),
            Ok(None) => None,
            Err(Failure::Engine(status)) => Some((vec![Err(status)], None)),
            Err(Failure::OpenAi(_)) => Some((
                vec![Err(Status::data_loss(
                    "OpenAI responder failed after HTTP headers",
                ))],
                None,
            )),
        }
    })
    .flat_map(stream::iter);
    let events = stream::iter(first.into_iter().map(|e| Ok(Bytes::from(e)))).chain(remaining);
    let mut response = Response::new(Body::from_stream(events));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    response
}
