## General rules
- Always try to solve the problem with the least abstraction.
- Use abstractions only and only if they are absolutely needed.
- Write a function only and only when more than one code path can share it.
- Between options of equal size, take the one that is correct on edge cases.
- Errors must handled idiomatically. Can be skipped in prototyping.
- Comment only the why the code cannot show

## Debugging and fixing issues
- Avoid shallow fixes.
- Find the root cause before attempting to fix an issue.
- Once a bug or issue found, think about how you can make an End-to-End test of it.

## Testing
- Tests must be dependable and can be trusted.
- Verify behavior with tests and do not rely on assumptions.
- Avoid unit tests. Focus entirely on End-to-End testing.
- Cover the edge cases that can realistically happen.

## Version control
- Never auto commit unless user explicitly allows that.
- If user asked you to commit changes, you must review them carefully before making any commit.
- Before any commit make sure that unnecessary files are ignored and do not get committed.

## Project and Dependency management
- Always manage dependencies with `uv` command, Unless and only if `uv` does not provide a complete solution for what you want to do.
- Avoid manually adding dependencies with deprecated versions to `pyproject.toml` file.
- Do not install heavy dependencies by yourself. Inform the user and provide a helpful message so he can install dependencies himself.
