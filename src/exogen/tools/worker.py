"""Internal isolated worker for allowlisted scientific tools."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from exogen.agents.schemas import Decision, ResearchState
from exogen.astronomy.data_loader import AcquisitionError, MastUnavailable, SectorUnavailable
from .registry import check_action


def main() -> None:
    try:
        request = json.load(sys.stdin)
        state = ResearchState.model_validate(request["state"])
        action = Decision.model_validate(request["action"])
        directory = Path(request["directory"]).resolve()
        if not directory.is_relative_to(Path.cwd().resolve()):
            raise ValueError("Artifact directory is outside the workspace.")
        spec = check_action(state, action.tool, action.arguments)
        with redirect_stdout(sys.stderr):
            result = spec.execute(state, directory, action.tool)
        print(result.model_dump_json())
    except Exception as exc:
        # Network messages can include credentials from external clients.
        if isinstance(exc, MastUnavailable):
            reason = "MAST network failure while acquiring TESS photometry."
        elif isinstance(exc, SectorUnavailable):
            reason = "The requested TESS sector is no longer available for acquisition."
        elif isinstance(exc, AcquisitionError):
            reason = "The TESS light-curve product could not be acquired or validated."
        else:
            reason = str(exc)[:300] if type(exc) is ValueError else type(exc).__name__
        print(json.dumps({"error": reason}))


if __name__ == "__main__":
    main()

