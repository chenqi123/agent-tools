"""Round Robin 轮询算法"""

from openjiuwentools.infer_router.routing.algorithms.base import LoadBalancingAlgorithm
from openjiuwentools.infer_router.schemas.agent_hints import RouteHint, WorkerInfo


class RoundRobinAlgorithm(LoadBalancingAlgorithm):
    """轮询算法 — 按 group 轮询，组内 prefill/decode 各自轮询"""

    def __init__(self):
        self.current_index = -1
        self.group_index = -1
        self.prefill_indices: dict[str, int] = {}
        self.decode_indices: dict[str, int] = {}

    def select_worker(self, workers: list[WorkerInfo], route_hint: RouteHint) -> WorkerInfo:
        self.current_index = (self.current_index + 1) % len(workers)
        return workers[self.current_index]

    def select_worker_pair(
        self,
        workers: dict[str, WorkerInfo],
        groups: dict[str, list[str]],
        route_hint: RouteHint,
    ) -> tuple[WorkerInfo, WorkerInfo]:
        from openjiuwentools.infer_router.schemas.agent_hints import WorkerType

        group_list = list(groups.keys())
        if not group_list:
            raise ValueError("No groups available")

        attempts = len(group_list)
        while attempts > 0:
            self.group_index = (self.group_index + 1) % len(group_list)
            group_name = group_list[self.group_index]
            workers_in_group = [workers[wid] for wid in groups[group_name] if wid in workers]

            prefill_workers = [w for w in workers_in_group if w.worker_type == WorkerType.PREFILL]
            decode_workers = [w for w in workers_in_group if w.worker_type == WorkerType.DECODE]

            if not prefill_workers or not decode_workers:
                attempts -= 1
                continue

            pi = self.prefill_indices.get(group_name, -1)
            pi = (pi + 1) % len(prefill_workers)
            self.prefill_indices[group_name] = pi

            di = self.decode_indices.get(group_name, -1)
            di = (di + 1) % len(decode_workers)
            self.decode_indices[group_name] = di

            return prefill_workers[pi], decode_workers[di]

        raise ValueError("No valid prefill or decode workers available")
