import random
from locust import HttpUser, between, task

QUERIES = [
    "What is the maximum weight limit for the rover?",
    "How heavy is the rover allowed to be?",
    "What is the rover mass limit in kg?",
    "What are the maximum length and breadth dimensions of the rover?",
    "How big can the rover footprint be?",
    "What are the weight and size rules for the buddy micro rover?",
    "What tasks are required in Instrument Maintenance?",
    "How heavy is the cache in Instrument Maintenance?",
    "What happens if the rover is overweight during a mission?",
    "What penalty applies when a rover exceeds the mass limit?",
]


class RagUser(HttpUser):
    wait_time = between(0.1, 0.3)

    @task
    def ask_question(self):
        self.client.post(
            "/query",
            json={
                "question": random.choice(QUERIES),
                "tenant_id": "default",
                "top_k": 4,
            },
        )