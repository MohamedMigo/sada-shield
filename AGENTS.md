# SADA Shield project rules

These rules cover the entire monorepo. The AIE241 submission has four team members. Keep personal identifiers outside the repository.

## Current scope

- Phase 0 covers the local shell, API health, SQLite, contracts, tests, CI and documentation. Begin model integration only after an explicit request for the next phase.
- Keep speech recognition, fraud NLP and audio deepfake analysis in separate Python packages inside the FastAPI application. Keep a single API process and a single Next.js frontend.
- Keep the frontend in TypeScript with strict checks and Tailwind CSS. Use the shared OpenAPI types for backend responses.
- Use SQLite for local storage. Keep database files, private audio, datasets, checkpoints, credentials and local environment files out of Git.

## Inference integrity

- Run heavy audio inference, benchmarks, evaluation and future fine-tuning in explicitly started Kaggle sessions. Keep local checks lightweight. Limit each local download to 50,000,000 bytes and keep local CUDA installations out of this workflow.
- Share reviewed code and licensed public test inputs only. Keep Kaggle credentials, private recordings, model caches and notebook outputs outside Git. Use Kaggle for batch experiments.

- Display a prediction, transcript, explanation or confidence value only when a real integrated model produced it for that input. Expose unavailable and failure states explicitly.
- Keep training, checkpoint downloads and dataset acquisition outside Phase 0. Module descriptions describe planned capabilities.
- Health checks measure API and storage availability. Preserve that meaning when adding inference readiness in a later phase.
- Test fixtures belong in tests. Keep them out of user-facing runtime paths.

## Collaboration and verification

- Coordinate Python and frontend changes through the versioned API contract. Regenerate OpenAPI and TypeScript declarations together using the commands in the README.
- Use a short-lived branch for each focused change. In the pull request, state the scope, affected module, contract impact and checks run.
- Test both success and unavailable states when changing service behavior. Use temporary databases in tests. Check navigation and narrow-screen layout when changing the shell.
- Run the relevant suites locally and both contract checks for API changes. Keep CI runnable on a clean checkout without models, private data, credentials or running services.
- Document actual command outcomes and any checks that could not run. Stop at the requested phase boundary.
