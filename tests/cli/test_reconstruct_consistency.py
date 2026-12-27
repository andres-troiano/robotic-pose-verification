from pose_verification.cli.reconstruct_view import reconstruct_observation
from pose_verification.cli.reconstruct_views import main as reconstruct_views_main
from pose_verification.datasets.robi_inventory import development_view_inventory


def test_batch_and_single_view_share_reconstruction_entrypoint() -> None:
    assert reconstruct_observation.__name__ == "reconstruct_observation"
    assert reconstruct_views_main.__name__ == "main"
    assert development_view_inventory()[3].view_key == "tube_fitting|4|Ensenso|PPF|10"
    assert development_view_inventory()[9].view_key == "zigzag|1|Ensenso|PPF|10"
