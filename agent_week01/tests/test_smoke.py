import pytest
from pydantic import BaseModel, Field, ValidationError


class SearchArgs(BaseModel):
    query: str
    top_k: int = Field(ge=1, le=10)


def test_valid_arguments():
    args = SearchArgs(
        query="Agent",
        top_k="5"
    )

    assert args.top_k == 5
    assert isinstance(args.top_k, int)


def test_invalid_arguments():
    with pytest.raises(ValidationError):
        SearchArgs(
            query="Agent",
            top_k=20
        )
