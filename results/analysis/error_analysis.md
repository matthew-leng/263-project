# AD-VQA60 — error analysis

## Baseline accuracy by subcategory

| subcategory | Qwen2-VL-7B | Qwen3-VL-30B-A3B | GPT-4o |
|---|---|---|---|
| relative_position | 86% | 71% | 71% |
| lane_occupancy | 14% | 14% | 29% |
| distance_ordering | 33% | 17% | 67% |
| event_ordering | 43% | 29% | 43% |
| action_prediction | 57% | 57% | 57% |
| traffic_light_transition | 17% | 17% | 50% |
| depth_ordering | 86% | 43% | 29% |
| occlusion_resolution | 0% | 100% | 100% |
| ego_motion | 17% | 50% | 50% |

## Slices and grounded-remedy delta


### by_scene_type

- **night**; Qwen2-VL-7B: 39%→61%; Qwen3-VL-30B-A3B: 56%→44%; GPT-4o: 56%→44%
- **urban**; Qwen2-VL-7B: 40%→45%; Qwen3-VL-30B-A3B: 40%→55%; GPT-4o: 55%→44%

### by_input_type

- **multi**; Qwen2-VL-7B: 35%→46%; Qwen3-VL-30B-A3B: 38%→42%; GPT-4o: 50%→48%
- **single**; Qwen2-VL-7B: 44%→53%; Qwen3-VL-30B-A3B: 50%→59%; GPT-4o: 59%→41%

### by_difficulty

- **easy**; Qwen2-VL-7B: 75%→88%; Qwen3-VL-30B-A3B: 38%→50%; GPT-4o: 25%→12%
- **hard**; Qwen2-VL-7B: 28%→45%; Qwen3-VL-30B-A3B: 59%→59%; GPT-4o: 69%→57%
- **medium**; Qwen2-VL-7B: 43%→43%; Qwen3-VL-30B-A3B: 30%→43%; GPT-4o: 48%→39%

## Qualitative failure cases (baseline)


**[S018] distance_ordering — Qwen2-VL-7B** (gold B, predicted A)
> Q: Three vehicles are visible ahead. Reading them left-to-right (the LEFTMOST, the MIDDLE, and the RIGHTMOST vehicle), order them from NEAREST to FARTHEST from the ego vehicle:
> Reasoning: 1. The leftmost vehicle is a white van, which is closest to the ego vehicle.
2. The middle vehicle is a black car, which is further away from the ego vehicle than the white van but closer than the rightmost vehicle.
3. The rightmost vehicle is a white truck, which is the farthest from the ego vehicle.

**[T009] action_prediction — Qwen2-VL-7B** (gold A, predicted B)
> Q: Given the vehicle's trajectory over the three frames shown, what is it MOST LIKELY to do immediately next?
> Reasoning: In the first frame, the vehicle is positioned in the middle of the intersection, moving towards the right side of the image. In the second frame, the vehicle has moved slightly closer to the right side of the intersection, indicating it is continuing its trajectory. In the third frame, the vehicle has moved further towards the right side of the intersection, continuing its path.

**[D012] occlusion_resolution — Qwen2-VL-7B** (gold D, predicted B)
> Q: One vehicle in the scene is partially occluded (hidden) by another vehicle. What is the depth relationship between the occluded vehicle and the one in front of it?
> Reasoning: In the image, there is a white van partially occluded by a silver car. The van is positioned in front of the silver car, indicating that the van is closer to the camera than the silver car. The silver car is further away from the camera, as it is partially hidden by the van.

**[T004] event_ordering — Qwen2-VL-7B** (gold D, predicted A)
> Q: Track the vehicle ahead across the three frames (in order). Over this sequence, what does that vehicle do relative to the ego vehicle?
> Reasoning: In the first frame, the white van is positioned in the center of the road. In the second frame, the van has moved slightly to the left, indicating a change in its lane. In the third frame, the van has moved further to the left, continuing to change lanes.

**[S016] distance_ordering — Qwen3-VL-30B-A3B** (gold D, predicted B)
> Q: Three vehicles are visible ahead. Reading them left-to-right (the LEFTMOST, the MIDDLE, and the RIGHTMOST vehicle), order them from NEAREST to FARTHEST from the ego vehicle:
> Reasoning: To determine the order of the three vehicles from nearest to farthest from the ego vehicle, we need to analyze their positions in the image based on perspective and size.

1.  **Identify the three vehicles:**
    -   **Leftmost vehicle:** This is the silver sedan parked on the left side of the road, near the front of the image.
    -   **Middle vehicle:** This is the white bus (or large van) located in the distance, in the center of the road, further down the street.
    -   **Rightmost vehicle:

**[S018] distance_ordering — Qwen3-VL-30B-A3B** (gold B, predicted D)
> Q: Three vehicles are visible ahead. Reading them left-to-right (the LEFTMOST, the MIDDLE, and the RIGHTMOST vehicle), order them from NEAREST to FARTHEST from the ego vehicle:
> Reasoning: To determine the order of the three vehicles from nearest to farthest from the ego vehicle, we need to analyze their positions in the image based on visual cues like size, perspective, and distance from the viewer.

1.  **Identify the three vehicles:**
    -   **Leftmost vehicle:** This is a white van, likely a Toyota Alphard or similar model, located in the left lane, ahead of the ego vehicle. It is relatively large in the frame.
    -   **Middle vehicle:** This is a dark-colored car, possibly 