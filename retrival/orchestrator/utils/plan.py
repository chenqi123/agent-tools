import re
from typing import Tuple, List, Set


BUILT_IN_ACTIONS = ["PLAN", "FINISH"]

def remove_think_blocks(text: str) -> str:
    pattern = r"<think>(.*?)</think>"
    return re.sub(pattern, "", text, flags=re.DOTALL)

class Plan:
    """
    Maintains the execution plan for the scheduler.
    
    This class parses responses from the LLM and maintains the plan
    throughout the scheduler's lifecycle.
    """
    def __init__(self, valid_worker_names: List[str]):
        # Initial parameters that remain constant throughout execution
        self._team = valid_worker_names

        # Runtime parameters that are updated during execution
        self._plan_list = list()
        self._current_step_id: int = -1
        self._send_to: str = ""
        self._message: str = ""
        self._action: str = "EXECUTE"
        self._done_steps: Set[int] = set()
        self._all_done: bool = False
        self._last_finished_step_id: int | None = None

    def _parse_action(self, text: str) -> Tuple[str, str]:
        """
        Parse a single action in the form "<action>: <content>", allowing multi-line content.

        :param text: Input string with key-value pairs.
        :type text: str
        :return: (action, content)
        :rtype: Tuple[str, str]
        """
        # Replace Chinese colon with English ones in case that LLM makes a mistake
        text = text.replace("：", ":")
        
        if not text or text.isspace():
            raise ValueError("Response must not be empty.")
        
        lines = text.splitlines()
        allowed_actions = set(self._team) | set(BUILT_IN_ACTIONS)
        key_pattern = re.compile(r'^\s*([A-Za-z0-9_\-]+)\s*:\s*(.*)$')

        action = None
        content_lines: List[str] = []
        for line in lines:
            if not line.strip().startswith('#'):
                match = key_pattern.match(line)
                if match and match.group(1) in allowed_actions:
                    if action is not None:
                        raise ValueError("At most one action is allowed in a response.")
                    action = match.group(1)
                    content_lines.append(match.group(2))
                    continue
            if action is not None:
                content_lines.append(line)

        if action is None:
            raise ValueError("Response must contain a single '<action>: <content>' line.")

        # Trim leading/trailing empty lines in content
        while content_lines and content_lines[0].strip() == "":
            content_lines.pop(0)
        while content_lines and content_lines[-1].strip() == "":
            content_lines.pop()

        return action, "\n".join(content_lines)

    @staticmethod
    def _normalize_step_desc(desc: str) -> str:
        cleaned = (desc or "").strip()
        # Remove duplicated list prefixes produced by LLM, e.g. "1. 1. xxx".
        while True:
            next_cleaned = re.sub(r'^\s*\d+\.\s*', '', cleaned)
            if next_cleaned == cleaned:
                break
            cleaned = next_cleaned.strip()
        return cleaned

    @staticmethod
    def _parse_plan_str(text: str) -> List[Tuple[str, str]]:
        """
        Parse a structured steps string into a list of step-description and name pairs.
        
        Handles strings in the format: "1. Step One [<name1>]; 2. Step Two [<name2>]; ..."
        Extracts step descriptions and their corresponding bracketed names.
        
        :param text: Input string containing numbered steps with bracketed names.
        :type text: str
        :return: List of tuples where each tuple contains (step_description, name).
        :rtype: List[Tuple[str, str]]
        """
        pattern = r'(\d+\.\s*[^\[]+?)\s*\[([^\]]+)\]'
        matches = re.findall(pattern, text)
        return [(Plan._normalize_step_desc(desc), name.strip()) for desc, name in matches]

    def _update_plan(self, value: str) -> List[Tuple[str, str]]:
        plan_list = self._parse_plan_str(value)
        if not plan_list:
            raise ValueError("PLAN must contain at least one step.")

        for _, name in plan_list:
            if name not in self._team and name != "User":
                raise ValueError(
                    f"Invalid name in PLAN: {name}\nAvaliable members: {self._team} and User"
                )
        return plan_list

    def _update_step(self, value: str, n_steps: int) -> int:
        if not value.strip().isdigit():
            raise ValueError(f"<step index> must be an integer, got {value}")

        # ID starts from 0
        current_step = int(value) - 1
        if current_step < 0 or current_step >= n_steps:
            raise ValueError(f"<step index> must be in [1, {n_steps}], got {value}")
        return current_step

    def _compute_next_step_id(self) -> int:
        if not self._plan_list:
            return -1
        for idx in range(len(self._plan_list)):
            if idx not in self._done_steps:
                return idx
        return -1
    
    def _update_action(self, name: str, message: str) -> Tuple[str, str]:
        if name not in self._team and name != "User":
            raise ValueError(f"Invalid name: {name}\nAvaliable members: {self._team} and User")
        return name, message

    def parse(self, response: str) -> None:
        """
        Parse LLM response and create/update the plan.
        
        :param response: The response of LLM.
        :type response: str
        """
        if not isinstance(response, str):
            content = getattr(getattr(response, "choices", [None])[0], "message", None)
            if content is not None and hasattr(content, "content"):
                response = content.content
            else:
                raise TypeError(f"response must be str, got {type(response)}")
        if "<think>" in response:
            response = remove_think_blocks(response)

        action, content = self._parse_action(response)

        plan_list = None
        send_to = None
        message = None
        status = None

        if action == "PLAN":
            plan_list = self._update_plan(content)
            status = "PLAN"
            send_to = "PLAN"
            message = content
            self._done_steps = set()
            self._all_done = False
            self._last_finished_step_id = None
        elif action == "FINISH":
            status = "FINISH"
            send_to = "FINISH"
            message = content
            trimmed = (content or "").strip()
            if trimmed.upper() == "ALL":
                self._all_done = True
                self._done_steps = set(range(len(self._plan_list)))
                self._last_finished_step_id = None
            else:
                if not self._plan_list:
                    raise ValueError("FINISH requires an existing PLAN unless using ALL.")
                finished_step = self._update_step(trimmed, len(self._plan_list))
                self._done_steps.add(finished_step)
                self._last_finished_step_id = finished_step
                self._all_done = len(self._done_steps) == len(self._plan_list)
        else:
            send_to, message = self._update_action(action, content)
            status = "EXECUTE"

        # Everything is ok and we now update parameters
        self._plan_list = plan_list or self._plan_list
        self._send_to = send_to if send_to is not None else self._send_to
        self._message = message if message is not None else self._message
        self._action = status or getattr(self, "_action", "EXECUTE")
        if status in ("PLAN", "FINISH"):
            self._current_step_id = self._compute_next_step_id()

    def get_plan_list(self) -> List[str]:
        if not self._plan_list:
            return []
        return [f"{i + 1}. {desc} [{name}]" for i, (desc, name) in enumerate(self._plan_list)]

    def get_current_step_id(self) -> int:
        return self._current_step_id

    def get_send_to(self) -> str | None:
        return self._send_to or ""

    def get_message(self) -> str | None:
        return self._message or ""

    def get_current_action(self) -> str:
        return getattr(self, "_action", "EXECUTE")

    def get_context(self) -> str:
        if not self._plan_list:
            return ""
        next_todo = self._compute_next_step_id()
        def get_step_status(idx):
            if idx in self._done_steps:
                return "DONE"
            if idx == next_todo and next_todo != -1:
                return "TODO"
            return "PENDING"
        return "\n".join(
            [
                f"{i + 1}. {desc} [{name}] <{get_step_status(i)}>"
                for i, (desc, name) in enumerate(self._plan_list)
            ]
        )

    def is_all_done(self) -> bool:
        return self._all_done

    def get_last_finished_step_id(self) -> int | None:
        return self._last_finished_step_id
