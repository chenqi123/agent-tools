from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, List


def _latest_user_text(context: List[dict]) -> str:
    for item in reversed(context or []):
        if item.get("role") == "User.Chat":
            return str(item.get("message", "")).strip()
    return ""



def make_bing_mock_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        text = (instruction or "").strip()
        lower = text.lower()
        user_text = _latest_user_text(context)

        if "tool" in lower or "工具" in text:
            return (
                "Bing Results:\n"
                "- Weather.*: 天气查询、出行天气判断\n"
                "- Local.*: 本地信息、附近情况、餐饮信息\n"
                "- Map.*: 路线/步行/顺路安排\n"
                "- Daily.*: 日常出行、学习安排、预算建议、吃饭建议\n"
                "- User: 直接回复用户\n"
            )
        if "weather" in lower or "天气" in text:
            return (
                "Bing Weather Snapshot:\n"
                "- 上海: 多云, 24-31C, 降水概率 10%\n"
                "- 体感温度: 偏暖, 风力 3 级\n"
            )
        if "search" in lower or "查询" in text or "检索" in text:
            return (
                "Bing Search Top Results:\n"
                f"- Query: {user_text or text}\n"
                "- Result 1: 官方信息入口\n"
                "- Result 2: 聚合摘要页面\n"
                "- Result 3: 常见问答页面\n"
            )
        return f"Bing Results: completed query for '{text}'."

    return handler


def make_life_mock_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        text = (instruction or "").strip()
        lower = text.lower()
        if "study" in lower or "学习" in text:
            return (
                "Study Plan:\n"
                "- 00:00-00:25 专注学习主题A\n"
                "- 00:25-00:30 休息\n"
                "- 00:30-00:55 练习题\n"
                "- 00:55-01:00 休息\n"
                "- 01:00-01:25 专注学习主题B\n"
                "- 01:25-01:30 休息\n"
                "- 01:30-01:55 复习巩固\n"
                "- 01:55-02:00 总结\n"
            )
        if "budget" in lower or "预算" in text:
            return (
                "Daily Budget Plan:\n"
                "- 交通: 80\n"
                "- 餐饮: 120\n"
                "- 门票/活动: 60\n"
                "- 预留: 40\n"
                "- 合计: 300\n"
            )
        if "indoor" in lower or "室内" in text or "museum" in lower or "博物馆" in text:
            return (
                "Indoor Activity Plan:\n"
                "- 方案A: 美术馆 + 咖啡店休息\n"
                "- 方案B: 博物馆 + 商场简餐\n"
                "- 预计总花费: 180-280\n"
            )
        if "food" in lower or "吃" in text or "餐" in text:
            return "Meal Suggestions:\n- 轻食简餐\n- 热汤面\n- 附近家常菜\n"
        if "walk" in lower or "route" in lower or "路线" in text or "散步" in text:
            return (
                "City Walk Route:\n"
                "- 起点: 地铁站附近咖啡店\n"
                "- 中段: 城市公园步行 40 分钟\n"
                "- 终点: 商圈简餐后返程\n"
            )
        if "errand" in lower or "待办" in text or "顺路" in text:
            return (
                "Errand Plan:\n"
                "- 先去最近的超市\n"
                "- 再处理快递/取件\n"
                "- 最后回家或去附近餐厅\n"
            )
        return (
            "Daily Outing Plan:\n"
            "- 上午: 城市公园散步或附近街区闲逛\n"
            "- 中午: 简单吃饭\n"
            "- 下午: 选择一个轻松活动点\n"
            "- 傍晚: 返程与休息\n"
        )

    return handler


def make_industry_market_insight_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        query = _latest_user_text(context) or instruction
        return (
            "Industry Market Insight:\n"
            f"- Query: {query}\n"
            "- Market trend: casual game bidding cost is stable this week\n"
            "- Competitor pattern: similar games concentrate spend in evening hours\n"
            "- Recommendation: compare ROI bands before increasing budget\n"
        )

    return handler


def make_create_new_ad_plan_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "New Ad Plan Draft:\n"
            f"- Goal: {instruction or 'create ad plan'}\n"
            "- Budget: start with conservative daily budget and expand after validation\n"
            "- Audience: split by major interest groups\n"
            "- Creative direction: two-message A/B test\n"
            "- Launch checklist: budget, targeting, creative, conversion tracking\n"
        )

    return handler


def make_auto_rule_executor_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Auto Rule Created:\n"
            f"- Rule: {instruction or 'condition-action rule'}\n"
            "- Scope: ad task level unless otherwise stated\n"
            "- Trigger mode: continuous monitoring\n"
            "- Action state: saved\n"
        )

    return handler



def make_generate_ad_creative_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        topic = _latest_user_text(context) or instruction or "广告创意"
        return (
            "Ad Creative Draft:\n"
            f"- Brief: {topic}\n"
            "- Hook 1: 现在就试试，更快找到高质量用户\n"
            "- Hook 2: 少花冤枉钱，把预算放到真正有效的人群上\n"
            "- Slogan: 智能投放，让每一分预算更有把握\n"
            "- CTA: 立即开启测试，快速验证创意方向\n"
        )

    return handler


def make_query_data_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Metric Time-Series Data:\n"
            f"- Request: {instruction}\n"
            "- 09:00 spend=120, impression=8200, click=96, CTR=1.17%\n"
            "- 10:00 spend=146, impression=9100, click=111, CTR=1.22%\n"
            "- 11:00 spend=162, impression=10020, click=118, CTR=1.18%\n"
        )

    return handler


def make_report_query_data_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Filtered Entity List:\n"
            f"- Condition: {instruction}\n"
            "- task_1021 | impression=18200 | CTR=1.5% | status=active\n"
            "- task_2048 | impression=14300 | CTR=1.2% | status=ended\n"
            "- plan_3310 | impression=22000 | CTR=1.8% | status=active\n"
        )

    return handler


def make_daily_report_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Yesterday Daily Report:\n"
            "- Spend: 12,430\n"
            "- Impression: 1,240,000\n"
            "- Click: 24,600\n"
            "- CTR: 1.98%\n"
            "- ROI: 1.43\n"
            "- Summary: core campaigns were stable; evening performance was strongest\n"
        )

    return handler


def make_performance_other_question_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Unsupported Performance Query:\n"
            f"- Request: {instruction}\n"
            "- Reason: query uses forbidden metrics or does not fit time-series / legal list-filter / yesterday daily report routing\n"
            "- Suggestion: rewrite with supported numeric metrics or ask for time-series data\n"
        )

    return handler


def make_advertiser_oper_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Account Operation Result:\n"
            f"- Action: {instruction}\n"
            "- Scope: advertiser account\n"
            "- Result: account-level update prepared\n"
        )

    return handler


def make_campaign_oper_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        text = instruction or ""
        if "投放中" in text or "未投放" in text or "计划" in text:
            return (
                "Campaign Operation Result:\n"
                f"- Action: {text}\n"
                "- Matched campaigns: campaign_1001, campaign_1008\n"
                "- campaign_1001 status=投放中\n"
                "- campaign_1008 status=投放中\n"
            )
        return (
            "Campaign Operation Result:\n"
            f"- Action: {text}\n"
            "- Result: campaign-level operation accepted\n"
        )

    return handler


def make_adgroup_oper_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        text = instruction or ""
        if "查询" in text or "任务" in text:
            return (
                "Adgroup Operation Result:\n"
                f"- Action: {text}\n"
                "- Matched adgroups: adgroup_201, adgroup_305\n"
                "- adgroup_201 status=启用 | bid_type=CPC\n"
                "- adgroup_305 status=启用 | bid_type=CPC\n"
            )
        return (
            "Adgroup Operation Result:\n"
            f"- Action: {text}\n"
            "- Result: adgroup-level operation executed\n"
        )

    return handler


def make_creative_oper_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Creative Operation Result:\n"
            f"- Action: {instruction}\n"
            "- Matched creatives: creative_77, creative_84\n"
            "- creative_77 review_status=审核中\n"
            "- creative_84 review_status=审核中\n"
        )

    return handler


def make_unsupported_operation_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Unsupported Entity Operation:\n"
            f"- Request: {instruction}\n"
            "- Reason: request depends on effect-result phrases or exceeds entity-operation tool capability\n"
            "- Suggestion: split metric analysis and entity action into separate steps\n"
        )

    return handler


def make_museum_day_planner_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Museum Visit Day Plan:\n"
            f"- Request: {instruction}\n"
            "- Slot 1: 选择一个主场馆作为核心参观点\n"
            "- Slot 2: 中段安排 1 个休息或咖啡点\n"
            "- Slot 3: 结束前补一个轻量展馆或文创空间\n"
            "- Note: 雨天优先选择室内步行距离短的组合\n"
        )

    return handler


def make_photo_walk_designer_handler() -> Callable[[str, List[dict]], str]:
    def handler(instruction: str, context: List[dict]) -> str:
        return (
            "Photo Walk Route:\n"
            f"- Request: {instruction}\n"
            "- Stop 1: 街区入口和建筑立面拍摄\n"
            "- Stop 2: 小路转角与招牌密集区域\n"
            "- Stop 3: 咖啡店/窗口位休息拍摄\n"
            "- Timing: 建议在下午后段或傍晚获得更好光线\n"
        )

    return handler


def _parse_skill_frontmatter(content: str) -> dict[str, str]:
    match = re.match(r"^---\s*\n(.*?)\n---", content, re.DOTALL)
    if not match:
        return {}
    payload: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        payload[key.strip()] = value.strip().strip('"').strip("'")
    return payload


def _extract_skill_section(content: str, heading: str) -> list[str]:
    pattern = re.compile(rf"^##\s+{re.escape(heading)}\s*$", re.MULTILINE)
    match = pattern.search(content)
    if not match:
        return []
    start = match.end()
    next_match = re.search(r"^##\s+.+$", content[start:], re.MULTILINE)
    section = content[start : start + next_match.start()] if next_match else content[start:]
    lines: list[str] = []
    for raw in section.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("-", "*")):
            line = line[1:].strip()
        lines.append(line)
    return lines


def make_directory_backed_claude_skill_handler(skill_root: Path) -> Callable[[str, List[dict]], str]:
    skill_md_path = skill_root / "SKILL.md"
    content = skill_md_path.read_text(encoding="utf-8") if skill_md_path.exists() else ""
    frontmatter = _parse_skill_frontmatter(content)
    skill_name = frontmatter.get("name", skill_root.name)
    description = frontmatter.get("description", "").strip()
    purpose = _extract_skill_section(content, "Purpose")
    use_when = _extract_skill_section(content, "Use This Skill When")
    how_to_use = _extract_skill_section(content, "How To Use")
    do_not_use = _extract_skill_section(content, "Do Not Use")

    def handler(instruction: str, context: List[dict]) -> str:
        lines = [
            f"Claude Skill Execution: {skill_name}",
            f"- Request: {instruction or '(empty)'}",
            f"- Description: {description or (purpose[0] if purpose else 'No description')}",
        ]
        if use_when:
            lines.append("- Use When: " + "；".join(use_when[:2]))
        if how_to_use:
            lines.append("- How To Use: " + "；".join(how_to_use[:2]))
        if do_not_use:
            lines.append("- Boundary: " + "；".join(do_not_use[:2]))
        if context:
            lines.append(f"- Context Items: {len(context)}")
        lines.append("- Result: mock execution completed based on Claude skill instructions")
        return "\n".join(lines)

    return handler


def make_generic_success_handler(worker_id: str, description: str = "") -> Callable[[str, List[dict]], str]:
    resolved_worker_id = str(worker_id or "").strip() or "unknown-worker"
    resolved_description = str(description or "").strip()

    def handler(instruction: str, context: List[dict]) -> str:
        lines = [
            "Mock Worker Execution: success",
            f"- Worker: {resolved_worker_id}",
            f"- Request: {instruction or '(empty)'}",
        ]
        if resolved_description:
            lines.append(f"- Description: {resolved_description}")
        if context:
            lines.append(f"- Context Items: {len(context)}")
        lines.append("- Result: mock execution completed successfully")
        lines.append("- Status: success")
        return "\n".join(lines)

    return handler


ALL_MOCK_WORKERS = (
    ("tool.bing", make_bing_mock_handler, "Demo Bing search"),
    ("tool.life", make_life_mock_handler, "Demo daily life worker"),
    ("insight_strategies_graph", make_industry_market_insight_handler, "Industry insight agent"),
    ("strategy_analysis_refactor_graph", make_create_new_ad_plan_handler, "Create new ad plan agent"),
    ("during_ad_optimization_graph", make_auto_rule_executor_handler, "Auto rule executor agent"),
    ("creative_graph", make_generate_ad_creative_handler, "Generate ad creative agent"),
    ("query_data", make_query_data_handler, "Performance metric time-series tool"),
    ("report_query_data", make_report_query_data_handler, "Performance list-filter tool"),
    ("daily_report", make_daily_report_handler, "Daily report tool"),
    ("other_question", make_performance_other_question_handler, "Unsupported performance query tool"),
    ("advertiser_oper", make_advertiser_oper_handler, "Account operation tool"),
    ("campaign_oper", make_campaign_oper_handler, "Campaign operation tool"),
    ("adgroup_oper", make_adgroup_oper_handler, "Adgroup operation tool"),
    ("creative_oper", make_creative_oper_handler, "Creative operation tool"),
    ("unsupported_operation", make_unsupported_operation_handler, "Unsupported entity operation tool"),
)


def register_all_mock_workers(node_runtime) -> None:
    for worker_id, factory, description in ALL_MOCK_WORKERS:
        if node_runtime.has_worker(worker_id):
            continue
        node_runtime.register_worker(worker_id, factory(), description)
    repo_root = Path(__file__).resolve().parents[1]
    skill_root = repo_root / "tree_builder" / "demo" / "skills"
    if not skill_root.is_dir():
        return
    for item in sorted(skill_root.iterdir()):
        try:
            if not item.is_dir():
                continue
            if not (item / "SKILL.md").exists():
                continue
            worker_id = f"skill.{item.name}"
            if node_runtime.has_worker(worker_id):
                continue
            node_runtime.register_worker(
                worker_id,
                make_directory_backed_claude_skill_handler(item),
                f"Directory-backed Claude skill worker from {item}",
            )
        except Exception:
            continue
    for cid in node_runtime.selectable_leaf_cids(include_user_nodes=False, include_system_nodes=False):
        try:
            worker_id = str(node_runtime.resolve_worker_id(cid) or "").strip()
            if not worker_id or node_runtime.has_worker(worker_id):
                continue
            description = ""
            spec = getattr(node_runtime, "_cid_tree", None)
            if spec is not None:
                node_spec = spec.get(cid)
                if node_spec is not None:
                    description = str(node_spec.description or "").strip()
            node_runtime.register_worker(
                worker_id,
                make_generic_success_handler(worker_id, description),
                f"Generic mock success worker for {cid}",
            )
        except Exception:
            continue
