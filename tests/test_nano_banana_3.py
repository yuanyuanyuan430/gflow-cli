"""Behavioral tests for ImageModelSpec single source of truth and Nano Banana 3."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import pytest
from click.testing import CliRunner
from starlette.testclient import TestClient

from gflow_cli.api.character import CHARACTER_MODELS
from gflow_cli.api.generation_route import (
    IMAGE_WIRE_MODELS,
    Route,
    choose_image_route,
    direct_can_serve,
    multi_ref_limit,
)
from gflow_cli.api.image import (
    IMAGE_MODEL_REGISTRY,
    IMAGE_MODEL_SPECS,
    MODEL_LABELS,
    Aspect,
    DirectShapeSupport,
    GenerateImageRequest,
    ImageRef,
    Model,
    ThinkingLevel,
    canonical_image_model_ids,
    cli_image_model_aliases,
    default_image_model,
    default_image_model_spec,
    image_model_spec,
    reference_cap_for,
    validate_image_model_registry,
)
from gflow_cli.api.model_catalog import (
    IGNORED_FAMILIES,
    IMAGE_FAMILY,
    UNLISTED_MODELS,
    Drift,
    classify_catalog,
    parse_htrjv_families,
)
from gflow_cli.api.transports._mc_common import (
    IMAGE_MODEL_MENU_MATCHERS,
    IMAGE_MODEL_WIRE_TOKENS,
    _image_body_models,
    _image_body_problem,
)
from gflow_cli.api.transports._ui_common import IMAGE_MODEL_OPTION_SELECTORS
from gflow_cli.api.transports.direct_http._image_upscale import (
    UPSCALABLE_IMAGE_MODELS,
    UPSCALABLE_IMAGE_WIRE_MODELS,
    is_upscalable_image_model,
)
from gflow_cli.api.transports.frame_builder import build_ogiz0b_body
from gflow_cli.cli_models import build_catalog
from gflow_cli.image_batch import ALLOWED_MODELS, DEFAULT_MODEL, prompt_items_from_texts
from gflow_cli.mcp import openai_api
from gflow_cli.mcp.server import build_app
from gflow_cli.mcp.tools import gflow_generate_image, gflow_list_models
from gflow_cli.worker.codec import build_image_request
from tests.api.transports._ogiz0b import submit_body

_BEFORE_RETIREMENTS = date(2026, 12, 1)
_REF_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
_REF_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
_LIVE_IMAGE_MENU = [
    "🍌 Nano Banana Pro",
    "🍌 Nano Banana 2.1",
    "🍌 Nano Banana 2 Lite",
    "🍌 Nano Banana 3",
]
_NB3_ALIASES = (
    "nano3",
    "nano-3",
    "nano-banana-3",
    "nano_banana_3",
    "nanobanana3",
    "paper-volcano",
    "paper_volcano",
)


def _decode_ogiz0b_entries(body: str) -> list[list[Any]]:
    qs = parse_qs(body)
    outer = json.loads(qs["f.req"][0])
    rpcid, inner_json, _, _ = outer[0][0]
    assert rpcid == "ogiZ0b"
    inner = json.loads(inner_json)
    return inner[1]


class TestImageModelRegistryInvariants:
    def test_registry_invariants_hold(self) -> None:
        validate_image_model_registry(IMAGE_MODEL_REGISTRY)
        assert [s.model for s in IMAGE_MODEL_REGISTRY if s.is_default] == [Model.NARWHAL]
        assert default_image_model() is Model.NARWHAL
        assert default_image_model_spec().canonical_alias == "nano2"
        assert set(IMAGE_MODEL_SPECS) == set(Model)
        assert len(IMAGE_MODEL_REGISTRY) == len(Model)
        assert ALLOWED_MODELS == cli_image_model_aliases()
        assert DEFAULT_MODEL == default_image_model_spec().canonical_alias
        assert openai_api.MODEL_IDS == canonical_image_model_ids()
        assert CHARACTER_MODELS == {"nano2": "Nano Banana 2", "nanopro": "Nano Banana Pro"}

    def test_rejects_zero_or_multiple_defaults(self) -> None:
        no_default = tuple(replace(s, is_default=False) for s in IMAGE_MODEL_REGISTRY)
        with pytest.raises(ValueError, match="exactly 1 default"):
            validate_image_model_registry(no_default)

        two_defaults = tuple(
            replace(s, is_default=True) if s.model is Model.PAPER_VOLCANO else s
            for s in IMAGE_MODEL_REGISTRY
        )
        with pytest.raises(ValueError, match="exactly 1 default"):
            validate_image_model_registry(two_defaults)

    def test_rejects_missing_model_coverage(self) -> None:
        incomplete = tuple(s for s in IMAGE_MODEL_REGISTRY if s.model is not Model.PAPER_VOLCANO)
        with pytest.raises(ValueError, match="cover every Model"):
            validate_image_model_registry(incomplete)

    def test_rejects_alias_collision_across_models(self) -> None:
        colliding = tuple(
            replace(s, extra_aliases=(*s.extra_aliases, "nano3"))
            if s.model is Model.GEM_PIX_2
            else s
            for s in IMAGE_MODEL_REGISTRY
        )
        with pytest.raises(ValueError, match="collides"):
            validate_image_model_registry(colliding)

    def test_rejects_direct_enabled_without_valid_wire_token(self) -> None:
        missing_wire = tuple(
            replace(s, wire_model_name=None) if s.model is Model.PAPER_VOLCANO else s
            for s in IMAGE_MODEL_REGISTRY
        )
        with pytest.raises(ValueError, match="wire_model_name"):
            validate_image_model_registry(missing_wire)

        mismatched_tokens = tuple(
            replace(s, accepted_wire_tokens=("BELUGA",)) if s.model is Model.PAPER_VOLCANO else s
            for s in IMAGE_MODEL_REGISTRY
        )
        with pytest.raises(ValueError, match="accepted_wire_tokens"):
            validate_image_model_registry(mismatched_tokens)

        missing_family = tuple(
            replace(s, catalog_family_key=None, unlisted_reason="unlisted")
            if s.model is Model.PAPER_VOLCANO
            else s
            for s in IMAGE_MODEL_REGISTRY
        )
        with pytest.raises(ValueError, match="catalog_family_key"):
            validate_image_model_registry(missing_family)

        bad_refs = tuple(
            replace(s, direct_shape=DirectShapeSupport(enabled=True, max_refs=0))
            if s.model is Model.PAPER_VOLCANO
            else s
            for s in IMAGE_MODEL_REGISTRY
        )
        with pytest.raises(ValueError, match="max_refs"):
            validate_image_model_registry(bad_refs)


class TestNanoBanana3AliasesAndCaps:
    @pytest.mark.parametrize(
        "alias",
        (*_NB3_ALIASES, "PAPER_VOLCANO", "  Nano3  ", "Nano-Banana-3"),
    )
    def test_from_cli_resolves_all_aliases(self, alias: str) -> None:
        assert Model.from_cli(alias) is Model.PAPER_VOLCANO

    @pytest.mark.parametrize("alias", _NB3_ALIASES)
    def test_cli_choice_and_batch_accept_all_nb3_aliases(self, alias: str) -> None:
        assert alias in ALLOWED_MODELS
        items = prompt_items_from_texts(
            ["glass mountain"],
            aspect_ratio="9:16",
            model=alias,
            count=1,
            source_label="test",
        )
        assert items[0].model == alias

    def test_metadata_and_reference_cap(self) -> None:
        spec = image_model_spec(Model.PAPER_VOLCANO)
        assert spec.canonical_alias == "nano3"
        assert spec.display_label == "Nano Banana 3"
        assert MODEL_LABELS[Model.PAPER_VOLCANO] == "Nano Banana 3"
        assert spec.catalog_family_key == "paper_volcano"
        assert spec.wire_model_name == "BELUGA_THINKING_MED"
        assert reference_cap_for(Model.PAPER_VOLCANO) == 3

        ok = GenerateImageRequest(
            prompt="p",
            model=Model.PAPER_VOLCANO,
            refs=(
                ImageRef(_REF_A),
                ImageRef(_REF_B),
                ImageRef("cccccccc-cccc-cccc-cccc-cccccccccccc"),
            ),
        )
        assert len(ok.refs) == 3

        with pytest.raises(ValueError, match="at most 3"):
            GenerateImageRequest(
                prompt="p",
                model=Model.PAPER_VOLCANO,
                refs=(
                    ImageRef(_REF_A),
                    ImageRef(_REF_B),
                    ImageRef("cccccccc-cccc-cccc-cccc-cccccccccccc"),
                    ImageRef("dddddddd-dddd-dddd-dddd-dddddddddddd"),
                ),
            )


class TestBodyModelExactMatching:
    def test_beluga_does_not_match_beluga_thinking_med(self) -> None:
        nb3_body = submit_body(model="BELUGA_THINKING_MED")
        assert _image_body_models(nb3_body) == {"BELUGA_THINKING_MED"}
        assert _image_body_problem(nb3_body, (), model=Model.PAPER_VOLCANO) is None
        problem = _image_body_problem(nb3_body, (), model=Model.NARWHAL)
        assert problem is not None
        assert "NARWHAL" in problem

    def test_beluga_thinking_med_does_not_match_beluga(self) -> None:
        nb21_body = submit_body(model="BELUGA")
        assert _image_body_models(nb21_body) == {"BELUGA"}
        assert _image_body_problem(nb21_body, (), model=Model.NARWHAL) is None
        problem = _image_body_problem(nb21_body, (), model=Model.PAPER_VOLCANO)
        assert problem is not None
        assert "PAPER_VOLCANO" in problem

    def test_prompt_text_cannot_spoof_model_slot(self) -> None:
        spoofed_nb3 = build_ogiz0b_body(
            prompt="a realistic BELUGA whale swimming",
            model="BELUGA_THINKING_MED",
            project_id="proj-1",
            recaptcha_token="tok",
            at_token="at",
            batch_id="batch-1",
            entry_seeds=(12345,),
            aspect=Aspect.PORTRAIT,
        )
        assert _image_body_problem(spoofed_nb3, (), model=Model.PAPER_VOLCANO) is None
        assert _image_body_problem(spoofed_nb3, (), model=Model.NARWHAL) is not None

        spoofed_nb21 = build_ogiz0b_body(
            prompt="render BELUGA_THINKING_MED logo",
            model="BELUGA",
            project_id="proj-1",
            recaptcha_token="tok",
            at_token="at",
            batch_id="batch-1",
            entry_seeds=(12345,),
            aspect=Aspect.PORTRAIT,
        )
        assert _image_body_problem(spoofed_nb21, (), model=Model.NARWHAL) is None
        assert _image_body_problem(spoofed_nb21, (), model=Model.PAPER_VOLCANO) is not None

    def test_mixed_multi_entry_models_are_rejected(self) -> None:
        entries = [
            [None, None, None, 1, 2, "BELUGA", None, [], [[["a"]]], None, None, None],
            [None, None, None, 2, 2, "BELUGA_THINKING_MED", None, [], [[["a"]]], None, None, None],
        ]
        inner = json.dumps([None, entries, 1, [], ["batch-1"]])
        body = f"f.req={json.dumps([[['ogiZ0b', inner, None, 'generic']]])}&at=tok&"
        assert _image_body_problem(body, (), model=Model.NARWHAL) is not None
        assert _image_body_problem(body, (), model=Model.PAPER_VOLCANO) is not None

    def test_word_boundary_fallback_for_non_ogiz0b_body(self) -> None:
        raw_nb3 = '["BELUGA_THINKING_MED"]'
        assert _image_body_models(raw_nb3) is None
        assert _image_body_problem(raw_nb3, (), model=Model.NARWHAL) is not None
        assert _image_body_problem(raw_nb3, (), model=Model.PAPER_VOLCANO) is None

        raw_nb21 = '["BELUGA"]'
        assert _image_body_models(raw_nb21) is None
        assert _image_body_problem(raw_nb21, (), model=Model.NARWHAL) is None
        assert _image_body_problem(raw_nb21, (), model=Model.PAPER_VOLCANO) is not None

    def test_wire_tokens_table_derived_from_registry(self) -> None:
        assert IMAGE_MODEL_WIRE_TOKENS[Model.NARWHAL] == ("NARWHAL", "BELUGA")
        assert IMAGE_MODEL_WIRE_TOKENS[Model.PAPER_VOLCANO] == ("BELUGA_THINKING_MED",)


class TestHtrjvCatalogAndFraming:
    def test_recorded_htrjv_parses_paper_volcano_and_upsampler_e_with_zero_drift(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "flow_htrjv_model_families.json"
        raw = json.loads(fixture.read_text(encoding="utf-8"))["families"]
        families = parse_htrjv_families(raw)
        by_key = {f.key: f for f in families}

        assert by_key["paper_volcano"].display_name == "🍌 Nano Banana 3"
        assert by_key["paper_volcano"].usages == ("BELUGA_THINKING_MED",)
        assert by_key["upsampler_e"].usages == ("UPSAMPLER_E",)
        assert IMAGE_FAMILY[Model.PAPER_VOLCANO] == ("paper_volcano", "BELUGA_THINKING_MED")
        assert "upsampler_e" in IGNORED_FAMILIES
        assert Model.IMAGEN_3_5 in UNLISTED_MODELS
        non_price_diffs = [
            d
            for d in classify_catalog(families, today=_BEFORE_RETIREMENTS)
            if d.kind is not Drift.PRICE
        ]
        assert non_price_diffs == []

    def test_missing_beluga_thinking_med_reports_break(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "flow_htrjv_model_families.json"
        raw = json.loads(fixture.read_text(encoding="utf-8"))["families"]
        families = parse_htrjv_families(raw)
        broken = [
            replace(f, usages=("BELUGA_THINKING_HIGH",)) if f.key == "paper_volcano" else f
            for f in families
        ]
        diffs = classify_catalog(broken, today=_BEFORE_RETIREMENTS)
        assert any(d.kind is Drift.BREAK and "BELUGA_THINKING_MED" in d.line for d in diffs)

    def test_ogiz0b_frame_builder_for_nb3_t2i_and_single_ref_i2i(self) -> None:
        t2i_body = build_ogiz0b_body(
            prompt="volcano at dawn",
            model=IMAGE_WIRE_MODELS[Model.PAPER_VOLCANO],
            project_id="proj-nb3",
            recaptcha_token="tok",
            at_token="at-nb3",
            batch_id="BATCH-1",
            entry_seeds=(42,),
            aspect=Aspect.PORTRAIT,
        )
        t2i_entries = _decode_ogiz0b_entries(t2i_body)
        assert len(t2i_entries) == 1
        assert len(t2i_entries[0]) == 12
        assert t2i_entries[0][2] is None
        assert t2i_entries[0][4] == 2
        assert t2i_entries[0][5] == "BELUGA_THINKING_MED"

        i2i_body = build_ogiz0b_body(
            prompt="volcano at dusk",
            model=IMAGE_WIRE_MODELS[Model.PAPER_VOLCANO],
            project_id="proj-nb3",
            recaptcha_token="tok",
            at_token="at-nb3",
            batch_id="BATCH-2",
            entry_seeds=(99,),
            aspect=Aspect.PORTRAIT,
            references=((_REF_A, "ref.png"),),
        )
        i2i_entries = _decode_ogiz0b_entries(i2i_body)
        assert len(i2i_entries) == 1
        assert len(i2i_entries[0]) == 12
        assert i2i_entries[0][2] == [[_REF_A, None, None, None, 1]]
        assert i2i_entries[0][5] == "BELUGA_THINKING_MED"


class TestDirectRoutingAndUpscale:
    def test_nb3_measured_direct_shapes(self) -> None:
        t2i = GenerateImageRequest(prompt="p", aspect=Aspect.PORTRAIT, model=Model.PAPER_VOLCANO)
        assert direct_can_serve(t2i)
        assert (
            choose_image_route(t2i, flow_host="flow.google.com", proxy_configured=False)
            is Route.DIRECT
        )

        cross_ref = GenerateImageRequest(
            prompt="p",
            aspect=Aspect.PORTRAIT,
            model=Model.PAPER_VOLCANO,
            refs=(ImageRef(_REF_A, in_project=False),),
        )
        assert direct_can_serve(cross_ref)
        assert (
            choose_image_route(cross_ref, flow_host="flow.google.com", proxy_configured=False)
            is Route.DIRECT
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"aspect": Aspect.LANDSCAPE},
            {"aspect": Aspect.SQUARE},
            {"aspect": Aspect.LANDSCAPE_FOUR_THREE},
            {"aspect": Aspect.PORTRAIT_THREE_FOUR},
            {"count": 2},
            {"refs": (ImageRef(_REF_A, display_name="a.png", in_project=True),)},
            {
                "refs": (
                    ImageRef(_REF_A, display_name="a.png"),
                    ImageRef(_REF_B, display_name="b.png"),
                )
            },
            {"reference_entity_names": ("Hero",)},
            {"thinking_level": ThinkingLevel.HIGH},
        ],
    )
    def test_nb3_unmeasured_shapes_route_to_ui(self, kwargs: dict[str, Any]) -> None:
        req = GenerateImageRequest(prompt="p", model=Model.PAPER_VOLCANO, **kwargs)
        assert not direct_can_serve(req)
        assert (
            choose_image_route(req, flow_host="flow.google.com", proxy_configured=False) is Route.UI
        )

    def test_multi_ref_limit_names_nano3(self) -> None:
        req = GenerateImageRequest(
            prompt="p",
            model=Model.PAPER_VOLCANO,
            refs=(ImageRef(_REF_A, display_name="a.png"), ImageRef(_REF_B, display_name="b.png")),
        )
        assert multi_ref_limit(req) == "several image references with nano3 (nano2 only)"

    def test_upscale_allowlist_includes_nb3_variants(self) -> None:
        assert Model.PAPER_VOLCANO in UPSCALABLE_IMAGE_MODELS
        assert Model.IMAGEN_3_5 not in UPSCALABLE_IMAGE_MODELS
        for token in (
            "BELUGA_THINKING_LOW",
            "BELUGA_THINKING_MED",
            "BELUGA_THINKING_HIGH",
            "PAPER_VOLCANO_VERTEX",
        ):
            assert token in UPSCALABLE_IMAGE_WIRE_MODELS
            assert is_upscalable_image_model(token)
        assert is_upscalable_image_model(Model.PAPER_VOLCANO)
        assert not is_upscalable_image_model(Model.IMAGEN_3_5)


class TestUiSelectorsAndParity:
    def test_ui_matchers_and_option_selectors(self) -> None:
        matcher = IMAGE_MODEL_MENU_MATCHERS[Model.PAPER_VOLCANO]
        assert [item for item in _LIVE_IMAGE_MENU if matcher.matches(item)] == ["🍌 Nano Banana 3"]
        assert not matcher.matches("🍌 Nano Banana 3 [Lower Priority]")
        assert not matcher.matches("🍌 Nano Banana 2.1")

        assert IMAGE_MODEL_OPTION_SELECTORS == {
            Model.NARWHAL: ("[role='menuitem']:has-text('Nano Banana 2'):not(:has-text('Lite'))",),
            Model.GEM_PIX_2: ("[role='menuitem']:has-text('Nano Banana Pro')",),
            Model.HARBOR_SEAL: ("[role='menuitem']:has-text('Nano Banana 2 Lite')",),
            Model.PAPER_VOLCANO: ("[role='menuitem']:has-text('Nano Banana 3')",),
            Model.IMAGEN_3_5: ("[role='menuitem']:has-text('Imagen 4')",),
        }

    def test_cli_models_and_mcp_list_models_parity(self) -> None:
        from gflow_cli.cli import main

        catalog = build_catalog()
        mcp_catalog = asyncio.run(gflow_list_models())
        assert mcp_catalog == catalog

        by_name = {entry["name"]: entry for entry in catalog["image"]["models"]}
        nb3 = by_name["PAPER_VOLCANO"]
        assert nb3["label"] == "Nano Banana 3"
        assert nb3["ref_cap"] == 3
        assert nb3["default"] is False
        assert "nano3" in nb3["aliases"]
        assert "paper-volcano" in nb3["aliases"]

        runner = CliRunner()
        for query in ("nano3", "paper_volcano", "PAPER_VOLCANO"):
            result = runner.invoke(
                main, ["models", "show", query, "--json"], catch_exceptions=False
            )
            assert result.exit_code == 0, result.output
            assert json.loads(result.output) == nb3

    def test_mcp_generate_image_and_codec_accept_nano3(self) -> None:
        req = build_image_request({"prompt": "volcano", "model": "nano3", "aspect": "9:16"})
        assert req.model is Model.PAPER_VOLCANO
        assert "nano3" in (gflow_generate_image.__doc__ or "")

    def test_openai_models_and_generations_accept_nano3(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        png = tmp_path / "out.png"
        png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
        captured: list[dict[str, Any]] = []

        async def fake_generate_image(**kwargs: Any) -> dict[str, Any]:
            captured.append(kwargs)
            return {"status": "completed", "files": [str(png)]}

        monkeypatch.setattr("gflow_cli.mcp.tools.gflow_generate_image", fake_generate_image)

        app = build_app(transport="http", host="127.0.0.1")
        with TestClient(app, base_url="http://127.0.0.1:8000") as client:
            models_resp = client.get("/v1/models")
            assert models_resp.status_code == 200
            ids = [entry["id"] for entry in models_resp.json()["data"]]
            assert ids == ["nano2", "nano-pro", "nano2-lite", "nano3", "image4"]

            for model_id in ("nano3", "paper_volcano"):
                gen_resp = client.post(
                    "/v1/images/generations",
                    json={"prompt": "volcano", "model": model_id, "size": "768x1376"},
                )
                assert gen_resp.status_code == 200, gen_resp.text
            assert [call["model"] for call in captured] == ["nano3", "paper_volcano"]
