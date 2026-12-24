"""The isaac-rl module: two models, `train` and `run`, in one process so they share the module's data folder (a trained
run's policy.pt is where the run model looks for it)."""

import asyncio
import json
import os

from viam.module.module import Module
from viam.resource.registry import Registry, ResourceCreatorRegistration
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic

from run_service import RunService
from train_service import TrainService

HERE = os.path.dirname(os.path.abspath(__file__))


def namespace() -> str:
    """The module's namespace, from meta.json (tools/setup.py writes it there)."""
    with open(os.path.join(os.path.dirname(HERE), "meta.json")) as f:
        module_id = json.load(f)["module_id"]
    ns, _name = module_id.split(":")
    if ns == "YOUR-NAMESPACE":
        raise SystemExit("meta.json still has the placeholder namespace: run `python tools/setup.py --org <your org id>` first")
    return ns


async def main():
    family = ModelFamily(namespace(), "isaac-rl")
    module = Module.from_args()
    for cls, name in ((TrainService, "train"), (RunService, "run")):
        cls.MODEL = Model(family, name)
        Registry.register_resource_creator(Generic.API, cls.MODEL, ResourceCreatorRegistration(cls.new, cls.validate_config))
        module.add_model_from_registry(Generic.API, cls.MODEL)
    await module.start()


if __name__ == "__main__":
    asyncio.run(main())
