import http from "k6/http";
import { check, sleep } from "k6";

// Run from this directory (or mount it at /loadtest with -w /loadtest in Docker)
// so the image path resolves next to this script.
const handImage = open("sample_hand.jpg", "b");

export const options = {
  // The model runs on CPU (~0.2-0.8 s per image), so a few virtual users are
  // enough to push CPU past the HPA target of 60% and scale 2 -> 4 pods.
  stages: [
    { duration: "30s", target: 2 },
    { duration: "2m", target: 4 },
    { duration: "30s", target: 0 },
  ],
  thresholds: {
    http_req_failed: ["rate<0.01"],
    http_req_duration: ["p(95)<2000"],
  },
};

export default function () {
  const res = http.post(`${__ENV.URL}/predict`, {
    file: http.file(handImage, "hand.jpg", "image/jpeg"),
  });
  check(res, {
    "status is 200": (r) => r.status === 200,
    "decision present": (r) => {
      try {
        return ["HOLDING", "EMPTY", "REVIEW"].includes(r.json("decision"));
      } catch (_err) {
        return false;
      }
    },
  });
  sleep(0.2);
}
