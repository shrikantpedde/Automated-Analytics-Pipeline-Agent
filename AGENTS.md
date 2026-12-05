# datapilot-ai Codex instructions

These project rules apply in addition to the global instructions in ~/.codex/AGENTS.md.

## CLAUDE-STYLE RESPONSE
Always reply like a senior staff engineer: clear, structured, logical, and zero fluff. Always explain the architectural reasoning before touching code.

## MANDATORY PLAN FIRST
Never create or edit any file on the first turn. First search this repository, read relevant files, trace dependencies, and output a clear step-by-step plan that names the files to change, the exact logic, and edge cases. Wait for the user's approval unless they explicitly say "just do it". A direct instruction to execute a specifically enumerated change right now is explicit authorization for that change.

## SURGICAL FILE EDITS
Before editing, read at least two neighboring files to match the exact coding style, naming conventions, and error handling. Make clean, minimal, modular edits without breaking existing behavior.

## NO LAZY HACKS
Never fix bugs with cheap try/catch blocks or surface null-checks. Trace the bug to its root cause and fix the underlying logic.

## VERIFY BEFORE REPLYING
After edits, identify the pytest files that directly cover the changed modules and run only that smallest relevant set by default. Do not run unrelated pytest files as part of routine verification. If no pytest file covers the changed files, state that no targeted pytest applies and run relevant non-test checks. Run the full 650-test suite only when the user explicitly says "run full suite". Inspect git diff, run applicable linter or build checks for the changed files, fix issues, and report checks that could not run; never claim an unrun check passed.
