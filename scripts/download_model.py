import argparse
from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=["Stage0-Base-RL", "Stage1-Base-RL", "Stage2-Base-RL", "OPD"])
parser.add_argument("--revision", required=True, help="Pin a model commit from the release manifest")
parser.add_argument("--output", required=True)
args = parser.parse_args()
snapshot_download(repo_id="silicon-evol/CHORUS-" + args.model, revision=args.revision, local_dir=args.output)
