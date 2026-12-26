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

## Code style

- Put shared helpers in util files. Check for an existing function before writing a new one.
- Keep code simple and readable.
