import json
from uuid import uuid4

import numpy as np
import pytest
import yaml

from semantic_router import (
    Chain,
    DecisionRouter,
    IndexedRouter,
    Merge,
    Route,
    load_router,
)
from semantic_router.calibration import Calibrator
from semantic_router.config import from_config, to_config
from semantic_router.decision_models import (
    GLiNER2DecisionModel,
    NaceDecisionModel,
    TypeSafeDecisionModel,
)
from semantic_router.encoders import (
    AzureOpenAIEncoder,
    BM25Encoder,
    DenseEncoder,
    OpenAIEncoder,
    TfidfEncoder,
)
from semantic_router.index import LocalIndex, PostgresIndex, QdrantIndex
from semantic_router.schema import Metric
from semantic_router.tokenizers import PretrainedTokenizer

# each keyword owns an axis, so "refund" is near "charged" and far from "crash"
AXES = {"refund": 0, "charged": 0, "crash": 1, "error": 1}

# secrets reach the routers through the environment and through constructor args;
# none of them may end up in a file
SECRETS = {
    "OPENAI_API_KEY": "sk-env-SECRET",
    "JEV_API_KEY": "jev-env-SECRET",
    "NACE_API_KEY": "nace-env-SECRET",
    "POSTGRES_CONNECTION_STRING": "postgresql://u:pg-env-SECRET@localhost:5432/db",
}
PASSED_SECRETS = ["jev-arg-SECRET", "nace-arg-SECRET", "qd-arg-SECRET", "pg-arg-SECRET"]


def fake_embed(self, docs, truncate=True):
    out = []
    for d in docs:
        v = np.zeros(3)
        for w in str(d).lower().split():
            if w in AXES:
                v[AXES[w]] += 1
        if not v.any():
            v[:] = 1
        out.append(list(v / np.linalg.norm(v)))
    return out


async def fake_aembed(self, docs, truncate=True):
    return fake_embed(self, docs)


@pytest.fixture(autouse=True)
def offline(monkeypatch, mocker):
    # a real OpenAIEncoder, so the file names a type AutoEncoder can build, but no network
    for k, v in SECRETS.items():
        monkeypatch.setenv(k, v)
    mocker.patch.object(OpenAIEncoder, "__call__", fake_embed)
    mocker.patch.object(OpenAIEncoder, "acall", fake_aembed)
    # a router reads its routes from the index once it's built; these postgres indexes
    # hold fake credentials, so stand in an empty table for those reads
    mocker.patch.object(PostgresIndex, "get_routes", return_value=[])
    mocker.patch.object(PostgresIndex, "get_utterances", return_value=[])


ROUTES = [
    Route(
        name="billing",
        utterances=["refund please", "charged twice"],
        description="Money already paid or owed.",
        confidence_threshold=0.9,
        metadata={"team": "finance"},
    ),
    Route(name="technical", utterances=["app crash", "error on save"]),
]
CALIBRATOR = Calibrator(method="platt", params={"a": [14.2], "b": [-11.1]})


def indexed(top_k: int | None = 3):
    return IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small"),
        routes=ROUTES,
        index=LocalIndex(),
        top_k=top_k,
        aggregation="max",
        confidence_threshold=0.5,
        calibrator=CALIBRATOR,
        refresh_interval=30.0,
    )


def hybrid(top_k: int | None = 5):
    return IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small"),
        sparse_encoder=TfidfEncoder(),
        routes=ROUTES,
        alpha=0.6,
        top_k=top_k,
    )


def decision():
    return DecisionRouter(
        model=TypeSafeDecisionModel(
            api_key="jev-arg-SECRET",
            base_url="https://example.test/",
            timeout=5.0,
            retries=1,
            concurrency=16,
        ),
        routes=ROUTES,
        instructions="Which team should take this?",
        confidence_threshold=0.8,
    )


def nace_decision():
    return DecisionRouter(
        model=NaceDecisionModel(api_key="nace-arg-SECRET", timeout=5.0),
        routes=ROUTES,
    )


@pytest.fixture
def no_weights(monkeypatch):
    # a GLiNER2DecisionModel that loads nothing: the file only needs its name and params
    monkeypatch.setattr(GLiNER2DecisionModel, "model_post_init", lambda self, ctx: None)


def local_decision():
    return DecisionRouter(
        model=GLiNER2DecisionModel(device="cpu", batch_size=16),
        routes=ROUTES,
        confidence_threshold=0.6,
    )


def chain():
    return Chain(routers=[indexed(), decision()], confidence_threshold=0.7)


def merge():
    return Merge(routers=[indexed(), hybrid(), decision()], weights=[1.0, 1.0, 2.0])


def save(router, tmp_path, fmt):
    path = tmp_path / f"router.{fmt}"
    if fmt == "yaml":
        router.to_yaml(path=path)
    else:
        router.to_json(path=path)
    return path


@pytest.mark.parametrize("fmt", ["yaml", "json"])
@pytest.mark.parametrize("build", [indexed, hybrid, decision, chain, merge])
def test_round_trip(build, fmt, tmp_path):
    router = build()
    loaded = load_router(path=save(router, tmp_path, fmt))
    assert type(loaded) is type(router)
    assert to_config(loaded) == to_config(router)
    assert [r.to_dict() for r in loaded.routes] == [r.to_dict() for r in router.routes]


@pytest.mark.parametrize("fmt", ["yaml", "json"])
@pytest.mark.parametrize("build", [indexed, hybrid], ids=lambda f: f.__name__)
def test_top_k_none_round_trip(build, fmt, tmp_path):
    router = build(top_k=None)
    path = save(router, tmp_path, fmt)
    data = (
        yaml.safe_load(path.read_text())
        if fmt == "yaml"
        else json.loads(path.read_text())
    )

    assert data["top_k"] is None
    loaded = load_router(path=path)
    assert isinstance(loaded, IndexedRouter)
    assert loaded.top_k is None
    assert to_config(loaded) == to_config(router)


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_file_says_which_router_it_is(fmt, tmp_path):
    text = save(chain(), tmp_path, fmt).read_text()
    data = yaml.safe_load(text) if fmt == "yaml" else json.loads(text)
    assert data["router_type"] == "chain"
    assert [r["router_type"] for r in data["routers"]] == ["indexed", "decision"]
    assert data["routers"][0]["encoder"] == {
        "type": "openai",
        "name": "text-embedding-3-small",
    }
    assert data["routers"][0]["index"] == {"type": "local"}
    assert data["routers"][1]["model"] == {
        "type": "typesafe",
        "name": "jev-latest",
        "base_url": "https://example.test/",
        "timeout": 5.0,
        "retries": 1,
        "concurrency": 16,
    }


def test_a_default_model_writes_only_its_type_and_name():
    router = DecisionRouter(model=TypeSafeDecisionModel(), routes=ROUTES)
    config = to_config(router).model_dump(mode="json")
    assert config["model"] == {"type": "typesafe", "name": "jev-latest"}


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_a_local_decision_router_round_trips(no_weights, fmt, tmp_path):
    router = local_decision()
    path = save(router, tmp_path, fmt)
    data = yaml.safe_load(path.read_text())
    assert data["model"] == {
        "type": "gliner2",
        "name": "fastino/GLiNER2.5-Decide",
        "device": "cpu",
        "batch_size": 16,
    }
    loaded = load_router(path=path)
    assert isinstance(loaded.model, GLiNER2DecisionModel)
    assert to_config(loaded) == to_config(router)


def test_a_default_local_model_writes_only_its_type_and_name(no_weights):
    router = DecisionRouter(model=GLiNER2DecisionModel(), routes=ROUTES)
    config = to_config(router).model_dump(mode="json")
    assert config["model"] == {"type": "gliner2", "name": "fastino/GLiNER2.5-Decide"}


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_a_nace_decision_router_round_trips(fmt, tmp_path):
    router = nace_decision()
    path = save(router, tmp_path, fmt)
    data = yaml.safe_load(path.read_text())
    assert data["model"] == {"type": "nace", "name": "drex-max", "timeout": 5.0}
    loaded = load_router(path=path)
    assert isinstance(loaded.model, NaceDecisionModel)
    # the key came from the environment, not the file
    assert loaded.model.api_key == SECRETS["NACE_API_KEY"]
    assert to_config(loaded) == to_config(router)


def test_a_default_nace_model_writes_only_its_type_and_name():
    router = DecisionRouter(model=NaceDecisionModel(), routes=ROUTES)
    config = to_config(router).model_dump(mode="json")
    assert config["model"] == {"type": "nace", "name": "drex-max"}


def test_a_1_0_0_decision_file_says_what_changed():
    old = {"router_type": "decision", "model": "jev-latest", "routes": []}
    with pytest.raises(ValueError, match="model: {type: typesafe"):
        from_config(config=old)


def test_an_unknown_decision_model_is_refused():
    config = to_config(decision()).model_dump(mode="json")
    config["model"] = {"type": "oracle", "name": "x"}
    with pytest.raises(ValueError, match="unknown decision model type"):
        from_config(config=config)


def test_a_key_in_the_decision_model_config_is_refused():
    config = to_config(decision()).model_dump(mode="json")
    config["model"]["api_key"] = "jev-key"
    with pytest.raises(ValueError, match="environment"):
        from_config(config=config)


def test_loaded_indexed_router_routes_the_same(tmp_path):
    router = indexed()
    loaded = load_router(path=save(router, tmp_path, "yaml"))
    for q in ["i want a refund", "it keeps crashing with an error", "hello"]:
        assert loaded(q, limit=None) == router(q, limit=None)


def test_loaded_router_keeps_its_calibrator(tmp_path):
    loaded = load_router(path=save(indexed(), tmp_path, "json"))
    assert loaded.calibrator is not None
    assert loaded.calibrator.to_dict() == CALIBRATOR.to_dict()
    assert loaded("i want a refund").calibrated
    # no labelled queries came with the file, so a route change drops the calibrator
    loaded.add(Route(name="support", utterances=["call a human"]))
    assert loaded.calibrator is None


def test_fitted_chain_keeps_its_calibrator(tmp_path):
    router = chain()
    router.calibrator = CALIBRATOR
    loaded = load_router(path=save(router, tmp_path, "yaml"))
    assert loaded.calibrator is not None
    assert loaded.calibrator.to_dict() == CALIBRATOR.to_dict()


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_no_secrets_in_the_file(fmt, tmp_path):
    # routes with no utterances, so the postgres router builds without a database
    described = [Route(name=r.name, description=r.name) for r in ROUTES]
    postgres = IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small"),
        routes=described,
        index=PostgresIndex(
            connection_string="postgresql://u:pg-arg-SECRET@localhost:5432/db",
            index_name=f"cfg-{uuid4().hex[:8]}",
        ),
    )
    qdrant = IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small"),
        routes=ROUTES,
        index=QdrantIndex(
            index_name=f"cfg-{uuid4().hex[:8]}", dimensions=3, api_key="qd-arg-SECRET"
        ),
    )
    text = save(
        Merge(routers=[postgres, qdrant, decision(), nace_decision()]), tmp_path, fmt
    ).read_text()
    for secret in [*SECRETS.values(), *PASSED_SECRETS]:
        assert secret not in text
    assert "SECRET" not in text


def test_index_params_round_trip(tmp_path):
    name = f"cfg-{uuid4().hex[:8]}"
    router = IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small"),
        routes=[Route(name="billing", description="money")],
        index=PostgresIndex(
            index_name=name, namespace="prod", metric=Metric.DOTPRODUCT
        ),
    )
    loaded = load_router(path=save(router, tmp_path, "yaml"))
    assert isinstance(loaded, IndexedRouter)
    assert isinstance(loaded.index, PostgresIndex)
    assert loaded.index.index_name == name
    assert loaded.index.namespace == "prod"
    # the file holds "dotproduct"; the index needs the enum back
    assert loaded.index.metric is Metric.DOTPRODUCT
    # the connection string came from the environment, not the file
    assert loaded.index.connection_string == SECRETS["POSTGRES_CONNECTION_STRING"]


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_a_remote_index_file_has_no_routes(fmt, tmp_path):
    # the index holds the routes, so saving neither reads them nor writes them; routes
    # with no utterances also mean the router builds without a database
    router = IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small"),
        routes=[Route(name="billing", description="money")],
        index=PostgresIndex(index_name=f"cfg_{uuid4().hex[:8]}"),
    )
    text = save(router, tmp_path, fmt).read_text()
    data = yaml.safe_load(text) if fmt == "yaml" else json.loads(text)
    assert "routes" not in data
    assert data["index"]["type"] == "postgres"
    assert to_config(router).routes is None


def test_an_in_memory_qdrant_file_keeps_its_routes(tmp_path):
    # qdrant's default location is in memory, so nothing would hold the routes
    router = IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small"),
        routes=ROUTES,
        index=QdrantIndex(index_name=f"cfg-{uuid4().hex[:8]}"),
    )
    loaded = load_router(path=save(router, tmp_path, "yaml"))

    def by_name(routes):
        # qdrant returns records in point-id order, not the order they were added
        return {
            r.name: {**r.to_dict(), "utterances": sorted(r.utterances)} for r in routes
        }

    assert by_name(loaded.routes) == by_name(ROUTES)


def test_a_0x_file_points_to_the_migration_guide(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "encoder_type": "openai",
                "encoder_name": "text-embedding-3-small",
                "routes": [{"name": "billing", "utterances": ["refund please"]}],
            }
        )
    )
    with pytest.raises(ValueError, match="0.x") as e:
        load_router(path=path)
    assert "migration-to-v1" in str(e.value)


def test_a_key_in_the_index_config_is_refused():
    config = to_config(indexed()).model_dump(mode="json")
    config["index"] = {"type": "pinecone", "index_name": "x", "api_key": "pc-key"}
    with pytest.raises(ValueError, match="environment"):
        from_config(config=config)


def test_a_typo_in_the_file_is_an_error():
    config = to_config(decision()).model_dump(mode="json")
    config["treshold"] = 0.5
    with pytest.raises(ValueError, match="treshold"):
        from_config(config=config)


def test_an_encoder_a_file_cannot_rebuild_is_refused(tmp_path):
    class FakeEncoder(DenseEncoder):
        name: str = "fake"

        def __call__(self, docs):
            return fake_embed(self, docs)

    router = IndexedRouter(encoder=FakeEncoder(), routes=ROUTES)
    with pytest.raises(ValueError, match="AutoEncoder"):
        router.to_yaml(path=tmp_path / "router.yaml")


def bm25(**kwargs):
    return IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small"),
        sparse_encoder=BM25Encoder(**kwargs),
        routes=ROUTES,
        alpha=0.3,
    )


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_bm25_settings_round_trip(fmt, tmp_path):
    router = bm25(k1=0.2, b=0.0)
    path = save(router, tmp_path, fmt)
    data = yaml.safe_load(path.read_text())
    assert data["sparse_encoder"] == {
        "type": "bm25",
        "name": "bm25",
        "k1": 0.2,
        "b": 0.0,
    }
    loaded = load_router(path=path)
    assert (loaded.sparse_encoder.k1, loaded.sparse_encoder.b) == (0.2, 0.0)
    for q in ["refund please", "charged for an app crash"]:
        assert loaded(q, limit=None) == router(q, limit=None)


def test_a_default_bm25_encoder_writes_only_its_type_and_name():
    config = to_config(bm25()).model_dump(mode="json")
    assert config["sparse_encoder"] == {"type": "bm25", "name": "bm25"}


def test_a_bm25_encoder_with_its_own_tokenizer_is_refused(tmp_path):
    router = bm25(tokenizer=PretrainedTokenizer("google-bert/bert-base-cased"))
    with pytest.raises(ValueError, match="tokenizer"):
        router.to_yaml(path=tmp_path / "router.yaml")


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_openai_dimensions_round_trip(fmt, tmp_path):
    router = IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small", dimensions=256),
        routes=ROUTES,
    )
    loaded = load_router(path=save(router, tmp_path, fmt))
    assert loaded.encoder.dimensions == 256


def test_azure_deployment_and_dimensions_round_trip(tmp_path, monkeypatch, mocker):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.test")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-02-01-preview")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-env-SECRET")
    mocker.patch.object(AzureOpenAIEncoder, "__call__", fake_embed)
    router = IndexedRouter(
        encoder=AzureOpenAIEncoder(
            name="text-embedding-3-large", deployment_name="prod", dimensions=1024
        ),
        routes=ROUTES,
    )
    path = save(router, tmp_path, "yaml")
    assert "SECRET" not in path.read_text()
    loaded = load_router(path=path)
    assert (loaded.encoder.deployment_name, loaded.encoder.dimensions) == ("prod", 1024)


@pytest.mark.parametrize("param", ["openai_api_key", "dimension"])
def test_an_encoder_param_a_file_cannot_hold_is_refused(param):
    config = to_config(indexed()).model_dump(mode="json")
    config["encoder"][param] = "x"
    with pytest.raises(ValueError, match="environment"):
        from_config(config=config)


def test_unknown_extension(tmp_path):
    path = tmp_path / "router.toml"
    path.write_text("router_type = 'decision'")
    with pytest.raises(ValueError, match="use .yaml, .yml or .json"):
        load_router(path=path)


def test_auto_encoder_knows_the_local_type():
    # AutoEncoder had a LOCAL branch but EncoderType had no LOCAL, so "local" was refused
    from semantic_router.config import _ENCODERS
    from semantic_router.encoders import LocalEncoder
    from semantic_router.schema import EncoderType

    assert EncoderType("local") is EncoderType.LOCAL
    assert _ENCODERS[LocalEncoder] is EncoderType.LOCAL


def test_a_local_encoder_round_trips(tmp_path):
    pytest.importorskip("sentence_transformers")
    from semantic_router.encoders import LocalEncoder

    router = IndexedRouter(
        encoder=LocalEncoder(),
        routes=[Route(name="billing", utterances=["refund please"])],
    )
    path = tmp_path / "router.yaml"
    router.to_yaml(path=path)
    loaded = load_router(path=path)
    assert isinstance(loaded.encoder, LocalEncoder)
    assert loaded.encoder.name == router.encoder.name


def test_an_encoder_block_without_a_name_uses_the_default_model(mocker):
    # name is optional in a file, so a hand-written block can give just the type
    from semantic_router.encoders import FastEmbedEncoder

    mocker.patch.object(FastEmbedEncoder, "_initialize_client")
    router = from_config(
        config={
            "router_type": "indexed",
            "encoder": {"type": "fastembed"},
            "routes": [],
        }
    )
    assert isinstance(router.encoder, FastEmbedEncoder)
    assert router.encoder.name == FastEmbedEncoder.model_fields["name"].default


@pytest.fixture
def cp1252_locale(mocker):
    # as on Windows, where Path.read_text and Path.write_text default to the locale codec
    from pathlib import Path

    read_text, write_text = Path.read_text, Path.write_text

    def read(self, encoding=None, errors=None, **kwargs):
        return read_text(self, encoding=encoding or "cp1252", errors=errors, **kwargs)

    def write(self, data, encoding=None, errors=None, newline=None):
        return write_text(
            self, data, encoding=encoding or "cp1252", errors=errors, newline=newline
        )

    mocker.patch.object(Path, "read_text", read)
    mocker.patch.object(Path, "write_text", write)


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_non_ascii_utterances_round_trip_on_a_non_utf8_locale(
    fmt, tmp_path, cp1252_locale
):
    utterances = ["Łukasz ✨", "환불해 주세요"]
    router = IndexedRouter(
        encoder=OpenAIEncoder(name="text-embedding-3-small"),
        routes=[Route(name="billing", utterances=utterances)],
        index=LocalIndex(),
    )
    path = save(router, tmp_path, fmt)
    assert "Łukasz ✨" in path.read_bytes().decode("utf-8")
    loaded = load_router(path=path)
    assert loaded.routes[0].utterances == utterances


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_a_litellm_encoder_round_trips(fmt, tmp_path, monkeypatch, mocker):
    from semantic_router.encoders import LiteLLMEncoder

    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-env-SECRET")
    mocker.patch("semantic_router.encoders.litellm._import_litellm")
    mocker.patch.object(LiteLLMEncoder, "encode_documents", fake_embed)
    mocker.patch.object(LiteLLMEncoder, "encode_queries", fake_embed)

    router = IndexedRouter(
        encoder=LiteLLMEncoder(name="mistral/mistral-embed"),
        routes=ROUTES,
        index=LocalIndex(),
    )
    cfg = to_config(router)
    assert cfg.encoder.type == "litellm"
    assert cfg.encoder.name == "mistral/mistral-embed"

    loaded = load_router(path=save(router, tmp_path, fmt))
    assert isinstance(loaded.encoder, LiteLLMEncoder)
    assert loaded.encoder.type == "mistral"
    assert loaded.encoder.name == "mistral-embed"
    assert to_config(loaded) == cfg
