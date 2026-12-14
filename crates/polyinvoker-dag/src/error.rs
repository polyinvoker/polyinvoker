use std::path::PathBuf;

use polyinvoker_inspect::InspectError;
use polyinvoker_ops::OpError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DagError {
    #[error("failed to read graph/subgraph file '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse TOML Graph IR: {0}")]
    TomlParse(#[from] toml::de::Error),

    #[error("failed to parse JSON Graph IR: {0}")]
    JsonParse(#[from] serde_json::Error),

    #[error("graph contains no nodes")]
    EmptyGraph,

    #[error("target node '{0}' does not exist in graph")]
    UnknownTargetNode(String),

    #[error("no output target specified in graph '[output]' section or evaluation call")]
    MissingOutputTarget,

    #[error("node '{node}' references unknown input node '{missing_input}'")]
    UnknownInputNode { node: String, missing_input: String },

    #[error("parameter error: {0}")]
    Param(String),

    #[error("cycle detected in DAG: {0}")]
    CycleDetected(String),

    #[error("subgraph expansion error at node '{node}': {message}")]
    Subgraph { node: String, message: String },

    #[error("error evaluating node '{node}': {source}")]
    NodeEval {
        node: String,
        #[source]
        source: OpError,
    },

    #[error("inspection/assertion error on node '{node}': {source}")]
    Inspect {
        node: String,
        #[source]
        source: InspectError,
    },
}
