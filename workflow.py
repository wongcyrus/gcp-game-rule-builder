"""CLI entrypoint for the Google ADK + Terraform GCP game rule builder."""
import asyncio
import logging

from workflow.runner import parse_args, run_workflow_via_adk_runner


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    config = parse_args()
    asyncio.run(run_workflow_via_adk_runner(config))


if __name__ == "__main__":
    main()
