"""Ingest route — trigger pipeline (Agents 1–4) as a background task."""

import uuid

from fastapi import APIRouter, BackgroundTasks

from api.schemas import IngestRequest, IngestResponse
from core.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()

# In-memory job status store (production: use Redis or DB)
_jobs: dict[str, dict] = {}


def _run_pipeline(job_id: str, dataset_ids: list[str], limit: int) -> None:
    """Execute the ingestion pipeline in the background and stream progress."""
    _jobs[job_id]["status"] = "running"
    _jobs[job_id]["current_stage"] = "Initializing"
    _jobs[job_id]["logs"] = ["Pipeline started"]

    try:
        from workflow import get_app

        app = get_app()
        
        # Stream the graph execution to get real-time state updates
        final_state = {}
        for output in app.stream(
            {"dataset_ids": dataset_ids, "limit": limit},
            config={"configurable": {"thread_id": job_id}},
        ):
            # output is a dict where key is the node name, value is the state update returned by that node
            for node_name, state_update in output.items():
                if "stage" in state_update:
                    _jobs[job_id]["current_stage"] = state_update["stage"]
                if "logs" in state_update:
                    _jobs[job_id]["logs"].extend(state_update["logs"])
                
                # Keep accumulating the final state to get the total counts at the end
                final_state.update(state_update)

        n_datasets = len(final_state.get("dataset_ids", []))
        n_profiles = len(final_state.get("profiles", {}))
        
        # sum the links properly
        n_links = 0
        model_links = final_state.get("model_links", {})
        if isinstance(model_links, dict):
            n_links = sum(len(v) for v in model_links.values() if isinstance(v, list))

        _jobs[job_id].update({
            "status": "completed",
            "current_stage": "Finished",
            "datasets_ingested": n_datasets,
            "profiles_created": n_profiles,
            "model_links_found": n_links,
        })
        logger.info(f"Job {job_id} completed: {n_datasets} datasets, {n_profiles} profiles, {n_links} links")

    except Exception as e:
        _jobs[job_id].update({
            "status": "failed", 
            "current_stage": "Error",
            "error": str(e)
        })
        if "logs" not in _jobs[job_id]:
            _jobs[job_id]["logs"] = []
        _jobs[job_id]["logs"].append(f"Failed with error: {str(e)}")
        logger.exception(f"Job {job_id} failed")


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=202,
    summary="Trigger dataset ingestion pipeline",
    description="Starts the pipeline as a background task. Returns immediately with a job ID.",
)
def ingest(
    request: IngestRequest,
    background_tasks: BackgroundTasks,
) -> IngestResponse:
    """Accept an ingest request and run the pipeline in the background."""
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "queued"}

    background_tasks.add_task(_run_pipeline, job_id, request.dataset_ids, request.limit)

    return IngestResponse(
        job_id=job_id,
        status="queued",
        message="Pipeline started. Use the job_id to check status.",
    )


@router.get(
    "/ingest/{job_id}",
    summary="Check ingestion job status",
    description="Returns the current status of a previously submitted ingest job.",
)
def get_job_status(job_id: str) -> dict:
    """Return the status of an ingestion job."""
    if job_id not in _jobs:
        return {"job_id": job_id, "status": "not_found"}
    return {"job_id": job_id, **_jobs[job_id]}
