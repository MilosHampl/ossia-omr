# Source offer (AGPL edition of the ossia OMR service)

This image was built with `OMR_EDITION=agpl`. It contains programs licensed under the GNU Affero General Public License v3.0:

- **homr** 0.7.0 (https://github.com/liebharc/homr), code and neural-network weights, unmodified.
- **Audiveris** 5.11.0 (https://github.com/Audiveris/audiveris), built unmodified from the tag `5.11.0`.

and the service that wraps them, `omr_engine` and `omr_server`, which is part of the same combined work for the purpose of
AGPL-3.0 section 13.

You may obtain the complete corresponding source code of this service, including the wrapper, from:

    https://github.com/MilosHampl/ossia-omr

Deployed versions (newest first):

| Deployed | Service revision | Image | Source in this repository |
|---|---|---|---|
| 2026-11-27 | ossia-omr-00002-6t8 | omr:agpl-e9b73503 | commit 70466cc (initial commit) |

The web app that calls this service is a separate program talking to it over HTTP with JSON and signed URLs; it contains no homr or
Audiveris code or weights and never sends them to a browser. The licence texts and notices of every component are in `LICENSE` and
`NOTICE.md`, shipped in this image under `/app/licences/`.
