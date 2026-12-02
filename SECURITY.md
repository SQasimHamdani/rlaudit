# Security Policy

## Supported versions
Only the latest release receives fixes.

## Reporting a vulnerability
Please **do not** open a public issue for security problems. Use GitHub's private reporting:
**Security > Report a vulnerability** on this repository. Include steps to reproduce and the
impact. You can expect an acknowledgement within a week.

## Scope
rlaudit makes no network requests and reads no files unless you pass one on the command line.
Relevant reports include any way to make it write somewhere you did not ask it to, or run code from
input that should be treated as data.
