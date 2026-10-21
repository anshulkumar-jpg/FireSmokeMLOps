import httpx,sys
from collections import Counter
c=httpx.Client(base_url="http://127.0.0.1:8000/api/v1",timeout=60)
t=c.post("/auth/login",json={"email":"anshul.kumar@rudraas.com","password":"Rudraas@1234"}).json()["token"]
c.headers["Authorization"]=f"Bearer {t}"
pid=c.get("/projects").json()[0]["id"]
cnt=Counter(r["status"] for r in c.get(f"/projects/{pid}/runs?limit=200").json()); print(dict(cnt))
sys.exit(0 if not any(cnt[s] for s in("queued","validating","running_inference","calculating_metrics")) else 1)
