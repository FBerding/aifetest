from typing import Literal

runtime_mode_name = Literal["single", "ddp"]
ddp_backend_name = Literal["gloo", "nccl"]
