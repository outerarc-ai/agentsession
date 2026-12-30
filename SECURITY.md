# Security policy

AgentSession is a research prototype. The reference gateway has **no built-in
authentication, TLS, tenant isolation, or rate limiting**, and it exposes
unaudited HTTP control endpoints. Run it only on trusted loopback/private
networks behind an authenticating proxy; do not expose it to the public
internet as-is.

## Reporting a vulnerability

Please do not open a public issue for security reports. Use GitHub's private
vulnerability reporting / Security Advisories for this repository, or contact
the maintainers directly through the OuterArc AI organization. Include a
reproduction, affected commit/version, and impact assessment.

## Supported scope

- Reference gateway (`src/ags_gateway.py`, `src/ags_protocol.py`,
  `src/ags_harness.py`) and `src/pi_delta_bridge.js`.
- Out-of-tree SGLang plugin (`src/engine_ext/`) and patches under
  `src/patches/`.

The project is experimental and provided without SLAs; see `LICENSE` for the
license terms, including the MITNC-1.1 source-available terms.
