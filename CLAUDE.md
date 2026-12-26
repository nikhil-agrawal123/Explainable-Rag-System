# Project rules

## Always log your work in `logs/`

Whenever you change, test or investigate something in this project, log it in the same turn, before your final reply.

- **File:** `logs/YYYY-MM-DD.md`, one per day. Add new entries at the end. Do not rewrite old entries; add a correction instead.
- **Time:** the real local time from `date`, never an estimate.
- **Format:**

  ```markdown
  ## HH:MM - Short title
  - **Done:** what was done
  - **Why:** the reason, or the problem it solves
  - **Files:** files changed, or "none"
  - **Result:** what was checked and what came out, including failures and anything not tested
  ```

- Mention every behaviour change.
- Never log secrets, tokens or personal data.

### Raw command output

- A hook (`.claude/hooks/log_command.py`) adds every shell command and its output to `logs/YYYY-MM-DD-commands.log`. Do not write to that file by hand.
- The hook cannot see output from a command that moved to the background. When it finishes, print its output file with a shell command so that it is logged.
- Do not print secrets. The hook hides only `NAME_KEY=value` style values and JWTs.

## Code style

- Put shared helpers in util files. Check for an existing function before writing a new one.
- Keep code simple and readable.
