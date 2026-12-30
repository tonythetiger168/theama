# BitStar ecosystem integration — engine proposal

Draft: no runtime changes or deployment.

## Theama App serving layer
Current Film / Avatar / Image API scaffold may return pending_engine. Add a service-to-service authorization boundary, scoped job ownership and per-product quota accounting before enabling real generation. Integrate Film/Image for ZaoLang and Avatar for WaveLive via bounded requests and job receipts. Consumer payment capture stays in billing services; never make engine completion itself a payment proof. Test offline with synthetic jobs, cancellation, quota denial and pending_engine; no GPU or paid requests.

Acceptance: independent release and offline synthetic fixtures; confirm rights, model availability and serving capacity before staging.
