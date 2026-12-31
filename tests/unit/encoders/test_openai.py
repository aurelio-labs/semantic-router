from unittest.mock import AsyncMock, Mock, patch

import pytest
import tiktoken
from openai import OpenAIError
from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.create_embedding_response import Usage

from semantic_router.encoders import OpenAIEncoder


@pytest.fixture
def mock_openai_client():
    with patch("openai.Client") as mock_client:
        yield mock_client


@pytest.fixture
def mock_openai_async_client():
    with patch("openai.AsyncClient") as mock_async_client:
        yield mock_async_client


@pytest.fixture
def openai_encoder(mock_openai_client, mock_openai_async_client):
    return OpenAIEncoder(openai_api_key="fake_key", max_retries=2)


class TestOpenAIEncoder:
    def test_openai_encoder_init_success(self, mocker):
        # -- Mock the return value of os.getenv 3 times: model name, api key and org ID
        side_effect = ["fake-model-name", "fake-api-key", "fake-org-id"]
        mocker.patch("os.getenv", side_effect=side_effect)
        encoder = OpenAIEncoder()
        assert encoder._client is not None

    def test_openai_encoder_init_unknown_model_name(
        self, mock_openai_client, mock_openai_async_client
    ):
        # a model served through openai_base_url (not an OpenAI model) has no
        # tiktoken mapping; the encoder must still build and truncate
        encoder = OpenAIEncoder(
            name="nomic-embed-text",
            openai_api_key="fake_key",
            openai_base_url="http://localhost:11434/v1",
        )
        assert encoder.name == "nomic-embed-text"
        assert encoder._truncate("hello world") == "hello world"

    def test_openai_encoder_init_no_api_key(self, mocker):
        mocker.patch("os.getenv", return_value=None)
        with pytest.raises(ValueError) as _:
            OpenAIEncoder()

    def test_openai_encoder_call_uninitialized_client(self, openai_encoder):
        # Set the client to None to simulate an uninitialized client
        openai_encoder._client = None
        with pytest.raises(ValueError) as e:
            openai_encoder(["test document"])
        assert "OpenAI client is not initialized." in str(e.value)

    def test_openai_encoder_init_exception(self, mocker):
        mocker.patch("os.getenv", return_value="fake-api-key")
        mocker.patch("openai.Client", side_effect=Exception("Initialization error"))
        with pytest.raises(ValueError) as e:
            OpenAIEncoder()
        assert (
            "OpenAI API client failed to initialize. Error: Initialization error"
            in str(e.value)
        )

    def test_openai_encoder_call_success(self, openai_encoder, mocker):
        mock_embeddings = mocker.Mock()
        mock_embeddings.data = [
            Embedding(embedding=[0.1, 0.2], index=0, object="embedding")
        ]

        mocker.patch("os.getenv", return_value="fake-api-key")
        mocker.patch("time.sleep", return_value=None)  # To speed up the test

        mock_embedding = Embedding(index=0, object="embedding", embedding=[0.1, 0.2])
        # Mock the CreateEmbeddingResponse object
        mock_response = CreateEmbeddingResponse(
            model="text-embedding-ada-002",
            object="list",
            usage=Usage(prompt_tokens=0, total_tokens=20),
            data=[mock_embedding],
        )

        responses = [OpenAIError("OpenAI error"), mock_response]
        mocker.patch.object(
            openai_encoder._client.embeddings, "create", side_effect=responses
        )
        with patch("semantic_router.encoders.openai.sleep", return_value=None):
            embeddings = openai_encoder(["test document"])
        assert embeddings == [[0.1, 0.2]]

    def test_openai_encoder_call_failure_non_openai_error(self, openai_encoder, mocker):
        mocker.patch("os.getenv", return_value="fake-api-key")
        mocker.patch("time.sleep", return_value=None)  # To speed up the test
        mocker.patch.object(
            openai_encoder._client.embeddings,
            "create",
            side_effect=Exception("Non-OpenAIError"),
        )
        with patch("semantic_router.encoders.openai.sleep", return_value=None):
            with pytest.raises(ValueError) as e:
                openai_encoder(["test document"])

        assert "OpenAI API call failed. Error: Non-OpenAIError" in str(e.value)

    def test_openai_encoder_call_rejects_empty_input(self, openai_encoder):
        with pytest.raises(ValueError) as e:
            openai_encoder([])

        assert "OpenAI encoder input cannot be empty." in str(e.value)
        openai_encoder._client.embeddings.create.assert_not_called()

    def test_openai_encoder_call_rejects_empty_string_input(self, openai_encoder):
        with pytest.raises(ValueError) as e:
            openai_encoder(["ok", ""])

        assert "contains an empty string at index 1" in str(e.value)
        openai_encoder._client.embeddings.create.assert_not_called()

    def test_openai_encoder_call_rejects_non_string_input(self, openai_encoder):
        with pytest.raises(ValueError) as e:
            openai_encoder(["ok", 123])  # type: ignore[list-item]

        assert "must contain only strings" in str(e.value)

    def test_openai_encoder_call_rejects_bare_string(self, openai_encoder):
        with pytest.raises(ValueError) as e:
            openai_encoder("test document")  # type: ignore[arg-type]

        assert "must be a list of strings" in str(e.value)

    def test_openai_encoder_call_sends_whitespace_unchanged(self, openai_encoder):
        # the API embeds whitespace-only input, and " hi " differently from "hi"
        openai_encoder._client.embeddings.create.return_value = CreateEmbeddingResponse(
            data=[
                Embedding(embedding=[0.1], index=0, object="embedding"),
                Embedding(embedding=[0.2], index=1, object="embedding"),
            ],
            model="text-embedding-3-small",
            object="list",
            usage=Usage(prompt_tokens=2, total_tokens=2),
        )

        assert openai_encoder([" hi ", "   "]) == [[0.1], [0.2]]
        _, kwargs = openai_encoder._client.embeddings.create.call_args
        assert kwargs["input"] == [" hi ", "   "]

    @pytest.mark.asyncio
    async def test_openai_encoder_acall_rejects_empty_input(self, openai_encoder):
        with pytest.raises(ValueError) as e:
            await openai_encoder.acall([])

        assert "OpenAI encoder input cannot be empty." in str(e.value)
        openai_encoder._async_client.embeddings.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_openai_encoder_acall_rejects_empty_string_input(
        self, openai_encoder
    ):
        with pytest.raises(ValueError) as e:
            await openai_encoder.acall([""])

        assert "contains an empty string at index 0" in str(e.value)
        openai_encoder._async_client.embeddings.create.assert_not_called()

    def test_openai_encoder_call_successful_retry(self, openai_encoder, mocker):
        mock_embeddings = mocker.Mock()
        mock_embeddings.data = [
            Embedding(embedding=[0.1, 0.2], index=0, object="embedding")
        ]

        mocker.patch("os.getenv", return_value="fake-api-key")
        mocker.patch("time.sleep", return_value=None)  # To speed up the test

        mock_embedding = Embedding(index=0, object="embedding", embedding=[0.1, 0.2])
        # Mock the CreateEmbeddingResponse object
        mock_response = CreateEmbeddingResponse(
            model="text-embedding-ada-002",
            object="list",
            usage=Usage(prompt_tokens=0, total_tokens=20),
            data=[mock_embedding],
        )

        responses = [OpenAIError("OpenAI error"), mock_response]
        mocker.patch.object(
            openai_encoder._client.embeddings, "create", side_effect=responses
        )
        with patch("semantic_router.encoders.openai.sleep", return_value=None):
            embeddings = openai_encoder(["test document"])
        assert embeddings == [[0.1, 0.2]]

    def test_retry_logic_sync(self, openai_encoder, mock_openai_client, mocker):
        # Mock the embeddings.create method to raise an error twice, then succeed
        mock_create = Mock(
            side_effect=[
                OpenAIError("API error"),
                OpenAIError("API error"),
                CreateEmbeddingResponse(
                    data=[
                        Embedding(
                            embedding=[0.1, 0.2, 0.3], index=0, object="embedding"
                        )
                    ],
                    model="text-embedding-3-small",
                    object="list",
                    usage={"prompt_tokens": 5, "total_tokens": 5},
                ),
            ]
        )
        mock_openai_client.return_value.embeddings.create = mock_create
        mocker.patch("time.sleep", return_value=None)  # To speed up the test

        # Patch the sleep function in the encoder module to avoid actual sleep
        with patch("semantic_router.encoders.openai.sleep", return_value=None):
            result = openai_encoder(["test document"])

        assert result == [[0.1, 0.2, 0.3]]
        assert mock_create.call_count == 3

    def test_no_retry_on_max_retries_zero(self, openai_encoder, mock_openai_client):
        openai_encoder.max_retries = 0
        # Mock the embeddings.create method to always raise an error
        mock_create = Mock(side_effect=OpenAIError("API error"))
        mock_openai_client.return_value.embeddings.create = mock_create

        with pytest.raises(OpenAIError):
            openai_encoder(["test document"])

        assert mock_create.call_count == 1  # Only the initial attempt, no retries

    def test_retry_logic_sync_max_retries_exceeded(
        self, openai_encoder, mock_openai_client, mocker
    ):
        # Mock the embeddings.create method to always raise an error
        mock_create = Mock(side_effect=OpenAIError("API error"))
        mock_openai_client.return_value.embeddings.create = mock_create
        mocker.patch("time.sleep", return_value=None)  # To speed up the test

        # Patch the sleep function in the encoder module to avoid actual sleep
        with patch("semantic_router.encoders.openai.sleep", return_value=None):
            with pytest.raises(OpenAIError):
                openai_encoder(["test document"])

        assert mock_create.call_count == 3  # Initial attempt + 2 retries

    @pytest.mark.asyncio
    async def test_retry_logic_async(
        self, openai_encoder, mock_openai_async_client, mocker
    ):
        # Set up the mock to fail twice, then succeed
        mock_create = AsyncMock(
            side_effect=[
                OpenAIError("API error"),
                OpenAIError("API error"),
                CreateEmbeddingResponse(
                    data=[
                        Embedding(
                            embedding=[0.1, 0.2, 0.3], index=0, object="embedding"
                        )
                    ],
                    model="text-embedding-3-small",
                    object="list",
                    usage={"prompt_tokens": 5, "total_tokens": 5},
                ),
            ]
        )
        mock_openai_async_client.return_value.embeddings.create = mock_create
        mocker.patch("asyncio.sleep", return_value=None)  # To speed up the test

        # Patch the asleep function in the encoder module to avoid actual sleep
        with patch("semantic_router.encoders.openai.asleep", return_value=None):
            result = await openai_encoder.acall(["test document"])

        assert result == [[0.1, 0.2, 0.3]]
        assert mock_create.call_count == 3

    @pytest.mark.asyncio
    async def test_retry_logic_async_max_retries_exceeded(
        self, openai_encoder, mock_openai_async_client, mocker
    ):
        # Mock the embeddings.create method to always raise an error
        async def raise_error(*args, **kwargs):
            raise OpenAIError("API error")

        mock_create = Mock(side_effect=raise_error)
        mock_openai_async_client.return_value.embeddings.create = mock_create
        mocker.patch("asyncio.sleep", return_value=None)  # To speed up the test

        # Patch the asleep function in the encoder module to avoid actual sleep
        with patch("semantic_router.encoders.openai.asleep", return_value=None):
            with pytest.raises(OpenAIError):
                await openai_encoder.acall(["test document"])

        assert mock_create.call_count == 3  # Initial attempt + 2 retries

    @pytest.mark.asyncio
    async def test_no_retry_on_max_retries_zero_async(
        self, openai_encoder, mock_openai_async_client
    ):
        openai_encoder.max_retries = 0

        # Mock the embeddings.create method to always raise an error
        async def raise_error(*args, **kwargs):
            raise OpenAIError("API error")

        mock_create = AsyncMock(side_effect=raise_error)
        mock_openai_async_client.return_value.embeddings.create = mock_create

        with pytest.raises(OpenAIError):
            await openai_encoder.acall(["test document"])

        assert mock_create.call_count == 1  # Only the initial attempt, no retries


def _embedding_response(docs):
    return CreateEmbeddingResponse(
        data=[
            Embedding(embedding=[float(d)], index=i, object="embedding")
            for i, d in enumerate(docs)
        ],
        model="text-embedding-3-small",
        object="list",
        usage=Usage(prompt_tokens=len(docs), total_tokens=len(docs)),
    )


class TestEmbedBatching:
    """The embeddings endpoint accepts at most 2048 inputs per request."""

    def test_call_splits_large_input_into_batches(self, openai_encoder):
        docs = [str(i) for i in range(2048 * 2 + 5)]
        create = openai_encoder._client.embeddings.create
        create.side_effect = lambda input, **kw: _embedding_response(input)

        result = openai_encoder(docs)

        assert [len(c.kwargs["input"]) for c in create.call_args_list] == [
            2048,
            2048,
            5,
        ]
        assert result == [[float(d)] for d in docs]

    @pytest.mark.asyncio
    async def test_acall_splits_large_input_into_batches(self, openai_encoder):
        docs = [str(i) for i in range(2048 + 1)]
        create = AsyncMock(side_effect=lambda input, **kw: _embedding_response(input))
        openai_encoder._async_client.embeddings.create = create

        result = await openai_encoder.acall(docs)

        assert [len(c.kwargs["input"]) for c in create.call_args_list] == [2048, 1]
        assert result == [[float(d)] for d in docs]


@pytest.fixture
def byte_encoder(mock_openai_client, mock_openai_async_client):
    """An encoder with an offline tiktoken encoding: one token per byte, and
    ``<|endoftext|>`` as a special token, so ``encode()`` raises on it just
    like the real encodings do."""
    encoding = tiktoken.Encoding(
        name="byte_test",
        pat_str=r"[\s\S]",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )
    with patch("tiktoken.encoding_for_model", return_value=encoding):
        yield OpenAIEncoder(openai_api_key="fake_key")


class TestTruncate:
    LIMIT = 8192

    def test_short_text_with_special_token_is_unchanged(self, byte_encoder):
        text = "hi <|endoftext|> there"
        assert byte_encoder._truncate(text) == text

    def test_long_text_with_special_token_is_truncated(self, byte_encoder):
        text = "<|endoftext|>" + "a" * self.LIMIT
        assert byte_encoder._truncate(text) == text[: self.LIMIT - 1]

    def test_long_text_logs_are_unchanged(self, byte_encoder, mocker):
        logger = mocker.patch("semantic_router.encoders.openai.logger")
        text = "a" * (self.LIMIT + 10)

        assert byte_encoder._truncate(text) == "a" * (self.LIMIT - 1)
        logger.warning.assert_called_once_with(
            f"Document exceeds token limit: {self.LIMIT + 10} > {self.LIMIT}"
            "\nTruncating document..."
        )
        logger.info.assert_called_once_with(f"Trunc length: {self.LIMIT - 1}")

    def test_call_embeds_long_text_with_special_token(self, byte_encoder):
        text = "<|endoftext|>" + "a" * self.LIMIT
        create = byte_encoder._client.embeddings.create
        create.side_effect = lambda input, **kw: _embedding_response(["1"])

        assert byte_encoder([text]) == [[1.0]]
        assert create.call_args.kwargs["input"] == [text[: self.LIMIT - 1]]

    @pytest.mark.asyncio
    async def test_acall_embeds_long_text_with_special_token(self, byte_encoder):
        text = "<|endoftext|>" + "a" * self.LIMIT
        create = AsyncMock(side_effect=lambda input, **kw: _embedding_response(["1"]))
        byte_encoder._async_client.embeddings.create = create

        assert await byte_encoder.acall([text]) == [[1.0]]
        assert create.call_args.kwargs["input"] == [text[: self.LIMIT - 1]]
