# FLOWEDIT Stage 2: rule for new unseen buildings

Version 2, 2026-12-11. Written before any building was drawn and before any forecast of one (version 1: see the log). The sha256 of this file is in `FLOWEDIT_BUILDING_RULE.log` and is the seed of every draw. A change to this file is a new version with a new hash: **all** buildings are drawn again, and the log names the reason. After the user freezes it, nothing changes.

## 1. Pool, in this order
1. Real scans, when they are ready: SMU SCIS1 level 2, then SMU Link. Their rooms and needs are marked by a person who has seen no forecast.
2. 16 drawn buildings: 8 families x 2. The order of the families is shuffled with the seed, once for the first eight and once for the second eight.

## 2. How a building is drawn
- Random numbers: `random.Random("<sha256>:<family>:<copy>:<attempt>")`, copy 1-2, attempt 0, 1, 2, ...
- **Plan:** `nh` corridors east-west and `nv` north-south cross and cut the inside into blocks. Rooms line the north and south sides. East-west corridors end at the outer wall. One or two entrances (2.2 m doors) lie at such ends.
- Drawn uniformly, in metres:

| family | nh | nv | corridor | block width | block depth | side rooms deep | side rooms wide | blocks hold | needs (objects) |
|---|---|---|---|---|---|---|---|---|---|
| office | 2 | 3-4 | 2.6-3.0 | 9-13 | 7-9 | 5.0-6.5 | 6-9 | rooms | water 3, coffee 2-3, print 2-3 |
| clinic | 2 | 3 | 2.8-3.2 | 11-15 | 7-9 | 5.5-6.5 | 6-8 | rooms | water 3, coffee 2-3, toilet 2 x 3 |
| hospital | 2 | 3-4 | 2.8-3.2 | 12-16 | 6-8 | 5.5-6.5 | 6-8 | rooms | water 3, coffee 2-3, toilet 2 x 3 |
| school | 2 | 2-3 | 3.0-3.6 | 11-16 | 9-12 | 6.5-8.0 | 7-9 | courtyards | water 3, snack 2-3, toilet 2 x 3 |
| university | 3 | 2-3 | 2.6-3.0 | 10-14 | 6-8 | 5.0-6.5 | 6-9 | rooms | water 3, coffee 2-3, print 2-3 |
| library | 2-3 | 3 | 3.0-3.6 | 7-10 | 5-7 | 5.0-7.0 | 7-10 | study rooms | water 3, print 2-3, snack 2-3 |
| station | 3 | 3-4 | 3.6-4.4 | 7-11 | 5-6 | 5.0-6.0 | 7-10 | shops | ticket 3, snack 3, water 2 |
| food court | 2-3 | 3-4 | 3.2-4.0 | 6-9 | 5-7 | 5.0-6.0 | 7-10 | kitchens | snack 3, coffee 3, toilet 2 x 3 |

- **Blocks** of rooms: 1 room per 5-7 m of width, each with one door to a drawn side; each block's first room has a door to both corridors with probability 0.5 (a lounge). Courtyards are void. Each north-south corridor other than the first and last gets doors at both mouths with probability 0.5 (fire doors).
- **Doors** 1.6-2.0 m wide, at least 1 m from a room's corner and from any seam between two zones of a corridor.
- **Furniture** (desk, table, bed, shelves) only in rooms, at least 0.95 m from every door.
- **Objects with a need** stand against a wall: 60 % in corridors, else in lounges, at least 10 m from the next of their need where possible; FLOWEDIT's own placement (`generate.Spots`) and refusals. Toilets stand in two side rooms.
- **People and needs:** 30 people and the visitors, as in `crowd.yaml` beside the generator. A washroom is one object with three places. Dwell: water 5 s (Arena's class), coffee 25 s, print 20 s, snack 20 s, ticket 35 s, toilet 75 s.
- **Attempt n+1** is drawn only when attempt n is not valid: geometry notes (overlap, door off a wall or under 1.6 m, object in a throat), Arena's use-point check finds a point people cannot reach, an inside door counts as an outer one, the crowd could leave the building, a room cannot be reached, or fewer than 8 or more than 24 work rooms or under 500 or over 1,800 m2. **Never** because of section 3, 5 or any forecast.

## 3. Geometry gate (no forecast, no crowd)
Endpoints: one per room or corridor part of at least 6 m2, as the route screen places them (0.5 m from obstacles, 1 m from doors, 3 m from entrances, 1.5 m from the spots people queue at).
- **Pair:** two endpoints whose shortest robot route is 8-45 m.
- **Real second way:** with the first route closed, the best other route is at most 1.3 x as long, at least 4 m away at its farthest, has at least 2 m2 of *wall* between it and the first (furniture does not count), and the robot fits: 0.43 m free beside both routes (Jackal 0.33 m plus 0.1 m).
- Routes are the robot's own: cflow planner without flow, inflation 0.73 m. Computed with a copy of its cost, then asked of the real Nav2 planner, both directions. The real one decides.

**A building passes when at least 10 % of its pairs, and at least 10 pairs, have a real second way, and at least 5 of these cost the robot at most 3 m extra.** All doors 1.6 m or wider; no object within 0.95 m of a door.

## 4. Crowd check (no forecast)
300 s of HumanSim, no robot, seed 1. Fails: any "unroutable leg"; a walker who stands within 1.5 m for 60 s without using an object, queueing or being within 3 m of a queue; a person who never leaves the room they start in. Walkers who circle their goal (a HumanSim fault, not the building's) are counted and reported. A failing building is out, not repaired.

## 5. Edit candidates
- 40 tries per type (move, insert, lock, door) with FLOWEDIT's generator, seed 1. Toilets are never moved or copied. Fewer when the building has no more (few doors).
- **Robot fit, no flow:** in the edited building at least one pair of section 3 must still have both ways, with 0.43 m free. Otherwise the candidate is out.
- **One edit** = one object or one door of one building. Locking, removing and moving the same door is one edit. All moves of one object are one edit. Two inserts for the same need within 3 m are one edit, so are two new doors within 3 m. The candidate with the largest G stands for it.
- **At most 3 edits per building**, largest G first.

## 6. Decided later, by the forecast
1. Frozen before the first forecast: this rule, the forecast method, its networks, the planner weights.
2. The outdated map is a **recording** of the unedited building (5 seeds), not a forecast.
3. Route screen G2.1, Q1-Q4 unchanged (`CLOSED_LOOP_RULE.md`, strict reading: Q3 4 m, Q2 walls only), then `cflow_route_check`: routes 4 m apart in both directions, robot fits.
4. Start seeds: the first ones where nobody starts within 1.4 m of the robot.
5. Go down the pool until there are 10 edits in 5 buildings, one of them a real scan if one is ready. **No redesign.** Every building is reported, also those with no edit.

## 7. Where judgement is left
Sections 1-5 are geometry and crowd only. Development of the generator uses draws with the seed `dev`; they never enter the pool.
