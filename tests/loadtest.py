from locust import HttpUser, task, between

class APILoadTest(HttpUser):
    wait_time = between(1, 2)

    @task
    def predict_discount(self):
        self.client.post(
            "/predict_discount",
            json={
                "actual_price": 24999,
                "rating": 4.4,
                "rating_count": 2150,
                "category": "Electronics|HomeTheater,TV&Video|Televisions|SmartTelevisions"
            }
        )
