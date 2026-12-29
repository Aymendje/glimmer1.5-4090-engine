# Contributing

Bug reports, measurements and pull requests are welcome.

## Scope

This engine targets one model (Muse Glimmer 1.5 30B, EXL3) on one card (RTX 4090). Changes that add other models, cards or backends are out of scope, unless they leave the existing paths as fast and as simple as they are.

## Before you open a pull request

1. Run the tests. They need neither a GPU nor CUDA:

   ```bash
   scripts/test-no-gpu.sh                    # on Linux
   python3 scripts/test_stream_client.py
   ```

   On macOS, run the first one in a container, as shown in the [README](README.md#run-the-tests).

2. If you changed a kernel, or anything that affects decoding, also run this on an RTX 4090:

   ```bash
   glimmer-bench --check-kernels
   glimmer-cli --model-dir /models --check-decisions
   glimmer-cli --model-dir /models --parity-suite
   ```

   Say so in the pull request if you have no RTX 4090. The tests don't cover the kernels.

3. For a speed change, give tokens per second before and after, on the same machine, model and prompts. Read "Rejected Experiments" in [ARCHITECTURE.md](ARCHITECTURE.md#9-optimization-history--rejected-experiments-do-not-re-try) first: the idea may have been measured already.

4. Update the README if you add or change a setting.

## Releases

1. Set the version in `Cargo.toml`, run `cargo update --workspace` to update `Cargo.lock`, and change the image tag in `docker-compose.yml`.
2. Push a release candidate tag such as `v1.2.3-rc1`. GitHub Actions builds the image, runs the tests and publishes it as `1.2.3-rc1`.
3. Run the parity suite with that image on an RTX 4090. GitHub's runners have no GPU, so nothing has checked the kernels yet.
4. Push the tag `v1.2.3`. This publishes `1.2.3` and moves `latest` to it.

## Rules that must hold

- Speculative decoding never changes the output distribution.
- A JSON Schema is enforced exactly or refused with HTTP 400.
- Every row a step writes has a reserved cache page.

The reasons are in [ARCHITECTURE.md](ARCHITECTURE.md).

The library crates are parts of this server, not published libraries. Their Rust interfaces can change in any version; only the HTTP interface, the settings and the saved files get upgrade notes.
