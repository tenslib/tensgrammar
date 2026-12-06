//! The README's example, as written there.

use std::sync::Arc;
use tensgrammar::Grammar;

#[test]
fn the_readme_example_runs() -> Result<(), Box<dyn std::error::Error>> {
    let grammar = Arc::new(Grammar::parse(r#"root ::= "yes" | "no""#, None)?);
    assert!(grammar.check("yes").is_ok());
    let mut matcher = grammar.matcher();
    matcher.accept_text("ye")?;
    assert!(!matcher.complete());

    let schema = serde_json::json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]});
    let (grammar, _warnings) = Grammar::from_json_schema(&schema)?;
    assert!(Arc::new(grammar).check(r#"{"n": 42}"#).is_ok());
    Ok(())
}
