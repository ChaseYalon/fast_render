mod interpreter;
mod lexer;
mod parser;
use std::sync::Arc;

use crate::{
    interpreter::{interpreter::Interpreter, lexer::Lexer, parser::Parser},
    plan::Plan,
    project::ProjectConfig,
};
pub struct GraphBuilder {}
impl GraphBuilder {
    pub fn new() -> GraphBuilder {
        return GraphBuilder {};
    }
    /// Parses `input` into a plan; `Plan::to_graph` turns it into nodes that can run.
    pub fn build(&self, input: String) -> (Arc<Plan>, ProjectConfig) {
        let mut l = Lexer::new(input);
        let mut p = Parser::new(l.lex().to_vec());
        let mut i = Interpreter::new(p.parse().to_vec());
        i.run();
        return (i.graph_root.unwrap(), i.cfg.unwrap());
    }
}
#[cfg(test)]
mod tests;
