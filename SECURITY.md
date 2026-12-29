# Security

## Report a problem

Please do not open a public issue for a security problem. On GitHub, open the **Security** tab of this repository and choose
**Report a vulnerability**. Only the maintainer sees the report.

Say what you did, what happened, and which version or commit you used. Leave out real API keys and private data.

Only the latest state of `main` gets fixes.

## What to know when you use it

- `memh ui` is made for one person on one computer. It listens on `127.0.0.1` and has no login, so do not make its port reachable
  from other computers.
- A configuration can start programs: `stdio:` runs a command line. Run only configurations that you trust.
- Runs and reports contain the questions, the answers and paths on your computer. Read a report before you pass it on.
