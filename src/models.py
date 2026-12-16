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
    Character indices define a half-open interval [start, end).
    Source locations are used for retrieval evaluation with IoU.

    Attributes:
        file_path: Path to the source file.
        first_character_index: Inclusive starting character index.
        last_character_index: Exclusive ending character index.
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
    Generate a UUID automatically if no question ID is supplied.

    Attributes:
        question_id: Unique identifier of the question.
        question: Natural-language question text.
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
    Extend UnansweredQuestion with reference information used
    for retrieval evaluation.

    Attributes:
        sources: Expected source locations for the question.
        answer: Ground-truth answer text.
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
    Support both ground-truth datasets and datasets containing
    questions without reference answers.

    Attributes:
        rag_questions: List of answered or unanswered questions.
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

    Attributes:
        question_id: Unique identifier of the question.
        question: Original question text.
        retrieved_sources: Source locations ranked by relevance.
    """
    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """
    Retrieved sources together with a generated answer.
    Extend MinimalSearchResults with the answer produced by
    the language model.

    Attributes:
        answer: Generated natural-language answer.
    """
    answer: str


class StudentSearchResults(BaseModel):
    """
    Retrieval results for an entire dataset.
    Attributes:
    search_results: Retrieval results for individual questions.
    k: Requested number of retrieved sources per question.
    """
    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """
    Generated answers for an entire dataset.
    Represent structured generation output for one or more questions.
    Attributes:
    search_results: Questions with retrieved sources and answers.
    k: Requested number of retrieved sources per question.
    """

    search_results: list[MinimalAnswer]
    k: int


# Internal processing models


class Chunk(MinimalSource):
    """
    A text fragment extracted from a source file.
    implicit id: Positions in the lists serve as IDs.
    explicit id: id as an attribute of the object.

    Extend MinimalSource with the extracted text. The position
    in the indexed chunk list serves as its implicit document ID.

    Attributes:
        text: Source text within the specified character span.
    """

    text: str
