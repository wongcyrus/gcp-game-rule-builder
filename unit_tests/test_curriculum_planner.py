from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from agents import config, task_dedup
from agents.gcp_curriculum_planner_agent import (
    CurriculumPlan,
    CurriculumSlot,
    create_curriculum_planner_agent,
    format_curriculum_planner_prompt,
    plan_curriculum_slots,
)
from agents.gcp_task_idea_agent import GcpTaskConcept, TaskIdeasMemory, TaskVariation
from workflow.idea_generator import (
    _format_scoped_avoid_section,
    _next_available_task_num,
    compute_next_archetype_batch,
    generate_task_idea,
)


def test_curriculum_planner_config_and_adk_factory() -> None:
    cfg = config.AdkModelConfig(
        project_id="proj-a",
        location="global",
        idea_model_id="gemini-3.8-flash",
        curriculum_planner_model_id="gemini-3.8-flash",
    )
    assert cfg.get_model_id_for_role("curriculum_planner") == "gemini-3.8-flash"
    assert cfg.get_max_tokens_for_role("curriculum_planner") == 8192
    assert cfg.get_temperature_for_role("curriculum_planner") == 0.4

    planner = create_curriculum_planner_agent()
    assert planner.name == "GcpCurriculumPlannerAgent"
    assert planner.output_schema is CurriculumPlan
    assert planner.include_contents == "none"
    assert planner.output_key == "curriculum_plan"
    assert planner.after_model_callback is not None


def test_expanded_fast_curriculum_services_include_compute_dns_cloudbuild() -> None:
    assert "compute" in task_dedup.CURRICULUM_SERVICES
    assert "dns" in task_dedup.CURRICULUM_SERVICES
    assert "cloudbuild" in task_dedup.CURRICULUM_SERVICES
    assert "cloudfunctions" not in task_dedup.CURRICULUM_SERVICES
    assert task_dedup._tf_type_to_service("google_dns_managed_zone") == "dns"
    assert task_dedup._tf_type_to_service("google_cloudbuild_trigger") == "cloudbuild"
    assert task_dedup._tf_type_to_service("google_compute_security_policy") == "compute"


def test_compute_next_archetype_batch_balances_counts() -> None:
    seq = compute_next_archetype_batch({"create": 50, "modify": 52, "debug": 51}, batch_size=5)
    assert seq == ["create", "create", "debug", "create", "modify"]

    forced = compute_next_archetype_batch({"create": 50, "modify": 52, "debug": 51}, batch_size=3, forced_task_type="debug")
    assert forced == ["debug", "debug", "debug"]


def test_scoped_avoid_section_compacts_large_memory() -> None:
    entries: dict[str, dict[str, Any]] = {}
    for i in range(50):
        svc = "dns" if i < 3 else "pubsub"
        entries[f"Concept {i}"] = {
            "concept": f"Concept {i}",
            "gcp_services": [svc],
            "tf_resource_types": [f"google_{svc}_res"],
            "variations": [{"objective": f"Long objective details for concept number {i} " * 3}],
        }

    scoped = _format_scoped_avoid_section(entries, scoped_services={"dns"}, compact_threshold=20)
    assert "Existing covered/failed concepts for target service(s) [dns]" in scoped
    assert "Other already-covered concept titles across the campus" in scoped
    # Detailed objective appears for dns tasks, not for pubsub tasks
    assert "Long objective details for concept number 0" in scoped
    assert "Long objective details for concept number 40" not in scoped
    assert "Concept 40" in scoped
    assert _next_available_task_num({"010_a", "613_b", "099_c"}) == 614


def test_plan_curriculum_slots_prompt_and_callable() -> None:
    existing = {
        "VPC Custom Firewall Egress": {
            "concept": "VPC Custom Firewall Egress",
            "gcp_services": ["vpc"],
            "tf_resource_types": ["google_compute_network", "google_compute_firewall"],
        }
    }
    prompt = format_curriculum_planner_prompt(
        existing_entries=existing,
        service_coverage={"dns": 0, "compute": 1, "vpc": 18},
        required_task_types=["create", "modify", "debug", "create", "modify"],
        avoid_services=["cloudtasks"],
    )
    assert "dns=0" in prompt
    assert "cross-service integrations" in prompt
    assert "VPC Custom Firewall Egress" in prompt
    assert "google_compute_firewall(1)" in prompt

    slot = CurriculumSlot(
        primary_service="dns",
        secondary_service="vpc",
        task_type="create",
        target_tf_resources=["google_dns_managed_zone", "google_dns_record_set"],
        feature_angle="Configure a private Cloud DNS zone attached to a custom VPC with an A record.",
        concept_seed="Private VPC DNS Zone Resolution",
    )
    assert slot.is_cross_service is True

    def fake_planner(p: str) -> CurriculumPlan:
        assert "dns=0" in p
        return CurriculumPlan(slots=[slot], rationale="Opens uncovered private Cloud DNS + VPC integration.")

    plan, resp = asyncio.run(
        plan_curriculum_slots(
            fake_planner,
            existing_entries=existing,
            service_coverage={"dns": 0, "vpc": 18},
            required_task_types=["create"],
        )
    )
    assert len(plan.slots) == 1
    assert plan.slots[0].primary_service == "dns"
    assert resp is None


def test_generate_task_idea_uses_curriculum_slot_and_compact_prompt(tmp_path: Path) -> None:
    mem = TaskIdeasMemory(memory_file=tmp_path / "mem.json")
    for i in range(45):
        mem.generated_ideas[f"PubSub Concept {i}"] = {
            "concept": f"PubSub Concept {i}",
            "gcp_services": ["pubsub"],
            "tf_resource_types": ["google_pubsub_topic"],
            "variations": [{"task_id": f"{100 + i:03d}_pubsub", "task_type": "create", "objective": "X" * 100}],
        }

    slot = CurriculumSlot(
        primary_service="dns",
        secondary_service="vpc",
        task_type="create",
        target_tf_resources=["google_dns_managed_zone", "google_dns_record_set"],
        feature_angle="Private Cloud DNS zone bound to a custom VPC.",
        concept_seed="Private VPC DNS Zone Resolution",
    )

    seen_prompts: list[str] = []

    def fake_idea_agent(prompt: str, **_kwargs: Any) -> GcpTaskConcept:
        seen_prompts.append(prompt)
        return GcpTaskConcept(
            concept="Private VPC DNS Zone Resolution",
            tags=["dns", "vpc"],
            description="Create a private Cloud DNS zone attached to a custom VPC network.",
            variations=[
                TaskVariation(
                    task_id="145_dns_private_zone_create",
                    difficulty="BEGINNER",
                    title="Private VPC DNS Zone",
                    objective="Configure a private DNS managed zone and internal A record.",
                    key_skills=["dns", "vpc"],
                    estimated_time=15,
                    task_type="create",
                ),
                TaskVariation(
                    task_id="146_dns_private_zone_int",
                    difficulty="INTERMEDIATE",
                    title="Private VPC DNS Zone Int",
                    objective="Configure private DNS forwarding.",
                    key_skills=["dns", "vpc"],
                    estimated_time=25,
                    task_type="modify",
                ),
                TaskVariation(
                    task_id="147_dns_private_zone_adv",
                    difficulty="ADVANCED",
                    title="Private VPC DNS Zone Adv",
                    objective="Debug private DNS peering.",
                    key_skills=["dns", "vpc"],
                    estimated_time=35,
                    task_type="debug",
                ),
            ],
        )

    concept = asyncio.run(
        generate_task_idea(
            fake_idea_agent,
            mem,
            curriculum_slot=slot,
            forced_task_type="create",
        )
    )
    assert concept.concept == "Private VPC DNS Zone Resolution"
    assert len(seen_prompts) == 1
    assert "ASSIGNED CURRICULUM BLUEPRINT" in seen_prompts[0]
    assert "Private VPC DNS Zone Resolution" in seen_prompts[0]
    assert "starting from unused ID prefix '145'" in seen_prompts[0]
    # Compacted avoid list omits long objectives of unrelated pubsub tasks
    assert ("X" * 80) not in seen_prompts[0]
