# models.py

"""Pydantic data models for the RAG pipeline."""

# uuid — generating Universally unique question identifiers
import uuid
from pydantic import BaseModel, Field


# Source models


class MinimalSource(BaseModel):
    """
    Location of a source within the indexed corpus.
    The moulinette will use these three fields to calculate Recall@k and IoU
    """
    file_path: str
    first_character_index: int
    last_character_index: int


# Input dataset models


class UnansweredQuestion(BaseModel):
    """
    A question without a reference answer.
    Pydantic automatically generates a unique id
    if one is not supplied, if value is missing.
    random Universally Unique Identifier
    128-bit identifier: 17526382-7764-4120-b5e8-2d3726b8a4da
    """
    question_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())
    )
    question: str


# inheritance of question_id and question from UnansweredQuestion
class AnsweredQuestion(UnansweredQuestion):
    """
    A question with its ground-truth answer and sources.
    model represents our ground-truth data,
    which we will use to evaluate retrieval.
    """
    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """
    A collection of answered or unanswered questions.
    | stands for "or"
    Our dataset can therefore contain questions with or
    without reference answers.
    We can use the same model to load files from both
    data/datasets/
    ├── AnsweredQuestions/
    └── UnansweredQuestions/
    """
    rag_questions: list[AnsweredQuestion | UnansweredQuestion]

# Output models


class MinimalSearchResults(BaseModel):
    """
    Retrieved sources for a single question.
    AnsweredQuestion	  sources	         Expected correct sources
    MinimalSearchResults  retrieved_sources	 Sources found by our algorithm
    AnsweredQuestion.sources
           ▼
     Recall@k + IoU
           ▲
    MinimalSearchResults.retrieved_sources
    """
    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """
    Retrieved sources together with a generated answer.
    """
    answer: str


class StudentSearchResults(BaseModel):
    """
    Retrieval results for an entire dataset.
    """
    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Generated answers for an entire dataset."""

    search_results: list[MinimalAnswer]
    k: int


# Internal processing models


class Chunk(MinimalSource):
    """
    A text fragment extracted from a source file.
    implicit id: Positions in the lists serve as IDs.
    explicit id: id as an attribute of the object.
    """

    text: str
