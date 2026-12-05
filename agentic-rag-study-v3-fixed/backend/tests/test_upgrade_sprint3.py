from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.agent.llm_router import LLMRouter
from app.config import Settings
from app.main import create_app
from tests.test_agent_chat import DeterministicHashEmbedder, KeywordOverlapScorer


def _make_sprint3_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        enable_reranker=True,
        enable_startup_warmup=False,
        auth_required=True,
        jwt_secret="test-sprint3-jwt-secret-key-32bytes!",
    )


def test_flashcards_quick_notes_sm2_and_galaxy_isolation(tmp_path: Path) -> None:
    async def fake_acompletion(**kwargs: Any):
        sys_msg = kwargs["messages"][0]["content"].lower()
        if "flashcard" in sys_msg or "study-deck" in sys_msg:
            content = json.dumps(
                {
                    "cards": [
                        {
                            "front": "What is Little's Law in queueing/SEPM scheduling?",
                            "back": "Little's Law relates average concurrency L = lambda * W for stable systems.",
                            "quick_notes": {
                                "bullets": [
                                    "L is mean items in system",
                                    "lambda is average arrival rate",
                                    "W is average wait/sojourn time",
                                ],
                                "key_formula_or_definition": "L = lambda * W",
                            },
                            "source_id": 1,
                            "difficulty": "Medium",
                        },
                        {
                            "front": "Explain COCOMO effort estimation equation.",
                            "back": "COCOMO estimates software effort as E = a * (KLOC)^b person-months.",
                            "source_id": 1,
                            "difficulty": "Hard",
                        },
                    ],
                    "topic_links": [
                        {
                            "from_topic": "Little's Law",
                            "from_source_id": 1,
                            "relation": "supports",
                            "to_topic": "COCOMO Effort",
                            "to_source_id": 1,
                            "explanation": "Scheduling throughput complements effort modeling.",
                        }
                    ],
                }
            )
            return {"choices": [{"message": {"content": content}}]}
        return {"choices": [{"message": {"content": "{}"}}]}

    router = LLMRouter(
        default_mode="cloud",
        groq_api_key="test-groq-key",
        acompletion_fn=fake_acompletion,
    )

    app = create_app(
        settings=_make_sprint3_settings(tmp_path),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        u1 = client.post(
            "/auth/signup",
            json={"email": "student1@uni.edu", "password": "password123"},
        )
        assert u1.status_code == 200
        h1 = {"Authorization": f"Bearer {u1.json()['access_token']}"}

        u2 = client.post(
            "/auth/signup",
            json={"email": "student2@uni.edu", "password": "password123"},
        )
        assert u2.status_code == 200
        h2 = {"Authorization": f"Bearer {u2.json()['access_token']}"}

        client.cookies.clear()

        up1 = client.post(
            "/upload",
            data={"subject": "SEPM"},
            files={
                "file": (
                    "sepm_metrics.txt",
                    (
                        "Page 1: Little's Law states L = lambda * W where L is concurrency, "
                        "lambda is arrival rate, and W is lead time. COCOMO effort E = a * (KLOC)^b."
                    ).encode("utf-8"),
                    "text/plain",
                )
            },
            headers=h1,
        )
        assert up1.status_code == 200, up1.text

        # Galaxy endpoint returns chunks for User 1 only and 0 for User 2
        g1 = client.get("/chunks/galaxy", headers=h1)
        assert g1.status_code == 200
        g1_data = g1.json()
        assert g1_data["total_chunks"] >= 1
        pt = g1_data["chunks"][0]
        assert pt["subject"] == "SEPM"
        assert -1.0 <= pt["x"] <= 1.0
        assert -1.0 <= pt["y"] <= 1.0
        assert -1.0 <= pt["z"] <= 1.0

        g2 = client.get("/chunks/galaxy", headers=h2)
        assert g2.status_code == 200
        assert g2.json()["total_chunks"] == 0

        # Upgraded Flashcards return quick_notes (always 3 bullets + key_formula_or_definition)
        fc = client.post(
            "/flashcards",
            json={"subject": "SEPM", "count": 2},
            headers=h1,
        )
        assert fc.status_code == 200, fc.text
        fc_data = fc.json()
        assert len(fc_data["cards"]) == 2
        assert len(fc_data["topic_links"]) == 1

        card1, card2 = fc_data["cards"]
        assert len(card1["quick_notes"]["bullets"]) == 3
        assert card1["quick_notes"]["key_formula_or_definition"] == "L = lambda * W"
        # Card 2 lacked quick_notes from LLM -> normalized deterministic fallback guarantees 3 bullets
        assert len(card2["quick_notes"]["bullets"]) == 3
        assert card2["quick_notes"]["key_formula_or_definition"]

        # SM-2 scheduling: Again -> Good -> Good progresses interval days cleanly
        r_again = client.post(
            "/flashcards/review",
            json={
                "card_id": card1["id"],
                "rating": "again",
                "subject": "SEPM",
                "topic": "Little's Law",
                "front": card1["front"],
            },
            headers=h1,
        )
        assert r_again.status_code == 200
        assert r_again.json()["interval_days"] == 0
        assert r_again.json()["repetitions"] == 0

        r_good1 = client.post(
            "/flashcards/review",
            json={"card_id": card1["id"], "rating": "good", "subject": "SEPM"},
            headers=h1,
        )
        assert r_good1.status_code == 200
        assert r_good1.json()["interval_days"] == 1
        assert r_good1.json()["repetitions"] == 1

        r_good2 = client.post(
            "/flashcards/review",
            json={"card_id": card1["id"], "rating": "good", "subject": "SEPM"},
            headers=h1,
        )
        assert r_good2.status_code == 200
        assert r_good2.json()["interval_days"] == 6
        assert r_good2.json()["repetitions"] == 2

        r_easy = client.post(
            "/flashcards/review",
            json={"card_id": card2["id"], "rating": "easy", "subject": "SEPM"},
            headers=h1,
        )
        assert r_easy.status_code == 200
        assert r_easy.json()["interval_days"] == 4

        reviews_u1 = client.get("/flashcards/reviews", headers=h1)
        assert reviews_u1.status_code == 200
        assert len(reviews_u1.json()) == 2
        reviews_u2 = client.get("/flashcards/reviews", headers=h2)
        assert reviews_u2.json() == []


def test_vtu_quiz_generate_grade_and_weak_topics_dashboard(tmp_path: Path) -> None:
    async def fake_acompletion(**kwargs: Any):
        sys_msg = kwargs["messages"][0]["content"].lower()
        if "paper setter" in sys_msg or "mock exam" in sys_msg or "vtu university" in sys_msg:
            content = json.dumps(
                {
                    "questions": [
                        {
                            "question_type": "mcq",
                            "question": "In TOC, a Deterministic Finite Automaton (DFA) transitions to how many states per symbol?",
                            "topic": "DFA Transitions",
                            "marks": 1,
                            "options": [
                                "Exactly one state",
                                "Zero or more states",
                                "Requires epsilon moves",
                                "Infinite stack",
                            ],
                            "correct_option": 0,
                            "explanation": "A DFA has a unique transition for each state and input symbol.",
                            "source_id": 1,
                        },
                        {
                            "question_type": "mcq",
                            "question": "Which language class is accepted by a Pushdown Automaton?",
                            "topic": "Pushdown Automata",
                            "marks": 1,
                            "options": [
                                "Context-Free Languages",
                                "Turing Unrecognizable",
                                "Only Finite Sets",
                                "None of these",
                            ],
                            "correct_option": 0,
                            "explanation": "PDAs accept context-free languages.",
                            "source_id": 1,
                        },
                        {
                            "question_type": "mcq",
                            "question": "Pumping Lemma for Regular Languages is used to prove what?",
                            "topic": "Pumping Lemma",
                            "marks": 1,
                            "options": [
                                "That a language is non-regular",
                                "That a DFA is minimal",
                                "NP-completeness",
                                "Undecidability of halting",
                            ],
                            "correct_option": 0,
                            "explanation": "Used by contradiction to show non-regularity.",
                            "source_id": 1,
                        },
                        {
                            "question_type": "mcq",
                            "question": "Which Chomsky hierarchy type corresponds to Regular Grammars?",
                            "topic": "Chomsky Hierarchy",
                            "marks": 1,
                            "options": ["Type 3", "Type 2", "Type 1", "Type 0"],
                            "correct_option": 0,
                            "explanation": "Regular grammars are Type 3.",
                            "source_id": 1,
                        },
                        {
                            "question_type": "short_answer",
                            "question": "State the formal 5-tuple definition of a DFA.",
                            "topic": "DFA Formal Definition",
                            "marks": 4,
                            "expected_answer": "M = (Q, Sigma, delta, q0, F) where Q is states, Sigma alphabet, delta transition function, q0 start state, F accepting states.",
                            "key_points": ["Q", "Sigma", "delta", "q0", "F"],
                            "explanation": "Include all 5 components of the tuple.",
                            "source_id": 1,
                        },
                    ]
                }
            )
            return {"choices": [{"message": {"content": content}}]}
        if "grade" in sys_msg:
            content = json.dumps(
                {
                    "earned_marks": 4,
                    "feedback": "Complete 5-tuple definition provided.",
                }
            )
            return {"choices": [{"message": {"content": content}}]}
        return {"choices": [{"message": {"content": "{}"}}]}

    router = LLMRouter(
        default_mode="cloud",
        groq_api_key="test-groq-key",
        acompletion_fn=fake_acompletion,
    )

    app = create_app(
        settings=_make_sprint3_settings(tmp_path),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        u1 = client.post(
            "/auth/signup",
            json={"email": "quizzer@uni.edu", "password": "password123"},
        )
        headers = {"Authorization": f"Bearer {u1.json()['access_token']}"}
        client.cookies.clear()

        up = client.post(
            "/upload",
            data={"subject": "TOC"},
            files={
                "file": (
                    "toc_notes.txt",
                    (
                        "A DFA is a 5-tuple M = (Q, Sigma, delta, q0, F). "
                        "PDAs recognize Context-Free Languages. Pumping Lemma proves non-regularity."
                    ).encode("utf-8"),
                    "text/plain",
                )
            },
            headers=headers,
        )
        assert up.status_code == 200

        q_gen = client.post(
            "/quiz/generate",
            json={"subject": "TOC", "count": 5},
            headers=headers,
        )
        assert q_gen.status_code == 200, q_gen.text
        quiz = q_gen.json()
        assert quiz["subject"] == "TOC"
        assert len(quiz["questions"]) == 5
        assert quiz["total_marks"] == 8

        # Answer 3 MCQs correctly, miss "Pumping Lemma" (q-3), answer short answer accurately
        answers = [
            {"question_id": "q-1", "selected_option": 0},
            {"question_id": "q-2", "selected_option": 0},
            {"question_id": "q-3", "selected_option": 2},
            {"question_id": "q-4", "selected_option": 0},
            {
                "question_id": "q-5",
                "text_answer": "M = (Q, Sigma, delta, q0, F) with start state q0 and final states F.",
            },
        ]
        graded = client.post(
            "/quiz/grade",
            json={"quiz_id": quiz["quiz_id"], "answers": answers},
            headers=headers,
        )
        assert graded.status_code == 200, graded.text
        g_data = graded.json()
        assert g_data["earned_marks"] == 7.0
        assert g_data["total_marks"] == 8
        assert g_data["score_percent"] == 87.5
        assert "Pumping Lemma" in g_data["weak_topics"]

        dash = client.get("/dashboard", headers=headers)
        assert dash.status_code == 200
        dash_data = dash.json()
        assert dash_data["quizzes_scored"] == 1
        assert dash_data["avg_quiz_score"] == 87.5
        weak_topics_dash = [w["topic"] for w in dash_data["weak_areas"]]
        assert "Pumping Lemma" in weak_topics_dash
