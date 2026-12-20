# AI-Powered Urban Intelligence: Rider and Pedestrian Risk Map from City Buses

Road Safety Hackathon 2027, Theme 02: Protecting Two-Wheeler Riders and Pedestrians. Team Krafters.

## 1. Theme and problem
Two-wheeler riders (46.2%) and pedestrians (20.6%) made up two-thirds of India's road deaths in 2024. Pothole crashes alone killed 2,385 people that year. Road departments have repair lists, but those lists do not show where the most riders and pedestrians are exposed, so the most dangerous spot is not always fixed first.

## 2. Solution overview
City buses cover the same roads every day, and many carry cameras. This software analyses road-facing bus video, finds hazards, measures how many riders and pedestrians are exposed to them, and produces a ranked list of sites to repair. It is for city road departments, bus operators and traffic police. The design runs the AI on a small computer in the bus. It keeps no video and sends only small JSON records. This prototype runs the same steps on recorded clips on a laptop; it has not been installed on a bus yet. Our three test clips are 633 MB of video and their JSON (`raw/`) is about 40 KB.

It builds on our team's Smart India Hackathon project on using buses as urban sensors. The rider and pedestrian risk ranking is new.

## 3. How it works
1. `detect.py` finds pedestrians, two-wheelers, vehicles and potholes in each video.
2. `verification.py` merges sightings within 15 m. A site is confirmed only after two separate bus passes with recorded GPS.
3. `scoring.py` ranks sites: 40% hazard, 40% people exposed, 20% repeat sightings. These weights are our judgement, not fitted to crash data.
4. `dashboard_server.py` shows the map and the ranked list, with the reason for each score.

## 4. Setup and run
Python 3.11. A GPU is optional but much faster.

```bash
pip install -r requirements.txt
python detect.py demo_pedestrians.mp4 demo_potholes.mp4
python dashboard_server.py          # http://localhost:5000, ranked list at /#ranked
python -m pytest tests
```

With a GPS log (CSV columns `t,lat,lng`, where `t` is seconds from the start of the video):

```bash
python detect.py clip.mp4 --gps track.csv --bus bus_04
```

Without `--gps`, positions are placeholders, the dashboard says so, and no site can be confirmed.

## 5. Data and components
| Item | Source | Licence |
|---|---|---|
| `yolov8n.pt` and the ultralytics library | Ultralytics, trained on COCO | AGPL-3.0 |
| `pothole_model.pt` | Third-party YOLOv12s weights (project name "Potholer", trained 27 March 2025, as recorded in the file). We did not train them. Original page not traced | AGPL-3.0, as marked in the file |
| YOLOv12 attention design | github.com/sunsmarterjie/yolov12 | see repository |
| Demo clips | Sample road clips, used only for testing | not recorded |
| Pothole Reporter app (reference; none of its code is in this ZIP) | github.com/coding-parrot/pothole-reporter, by Gaurav Sen | MIT |
| Flask, OpenCV, PyTorch, Leaflet | open-source projects | see each project |
| Map | OpenStreetMap, OpenMapTiles, Stadia Maps | see each provider |

Rough cost (our estimates): AI computer ₹30,000 to ₹55,000 per bus (online listings for NVIDIA Jetson Orin Nano Super); road-facing camera ₹2,000 to ₹5,000 per bus, only where missing.

## 6. Results and where it fails
The first two clips in the table are in this ZIP. The third (526 MB) is left out because of its size; its detections are in `raw/demo_traffic.json`.

Tested on 18 Dec 2026: three daytime clips, 197 s of video, processed on a laptop GPU (RTX 2050). Two full runs took 121 s and 178 s, or 1.6 and 1.1 times real time. Both gave the same detections.

| Clip | Potholes tracked | 3 s segments with pedestrians near vehicles |
|---|---|---|
| Unpaved road, filmed from a scooter (`demo_potholes.mp4`) | 4 | 0 |
| City junction, fixed camera (`demo_pedestrians.mp4`) | 0 | 15 |
| Dashcam, light traffic (not included) | 0 | 0 |

The 19 detections became 16 sites. None is confirmed, because the clips have no GPS. These are counts, not accuracy. The pothole weights carry their own training scores (precision 0.58, recall 0.51, mAP50 0.55) on a dataset we have not seen.

Where it fails:
- **It misses most water-filled potholes.** In 24 evenly spaced frames of the unpaved road clip we labelled 65 holes. At the current setting the model found 8 of them (recall 12%, precision 67%, overlap IoU 0.5). Lowering the threshold or enlarging the image did not fix this.
- It labelled a scooter mirror and the rider's hand as pedestrians.
- "Near vehicle" is judged in the image, not in metres, and also flags people standing safely on a pavement. It is not a near-miss measure.
- Not yet tested on a bus computer, on Indian bus video, at night, in rain, or with real GPS.

Not built yet: helmet detection, face and number plate blurring, and checking whether a site was repaired.

## 7. Demo and pitch links
- Demo video (`Krafters_Road_Safety_Film.mp4`): [team Drive folder](https://drive.google.com/drive/folders/1Ib6F2ucOcJ839np3i2jCubJP7-aiwdd8)
- Pitch deck (`Krafters_Pitch_Deck.pdf`): [team Drive folder](https://drive.google.com/drive/folders/1Ib6F2ucOcJ839np3i2jCubJP7-aiwdd8)
- Code: [github.com/karthikeyan-shankar/ai-powered-urban-intelligence](https://github.com/karthikeyan-shankar/ai-powered-urban-intelligence)

## 8. Team
- Indira K: Team Leader
- Karthikeyan S: AI and software
- Boomika S: research and data
- Aswin K L: testing and pilot planning

## Sources
- Deaths by road user: [Road Safety Hackathon 2027 page](https://coers.iitm.ac.in/road-safety-hackathon-2027/)
- Pothole deaths: [PTI report of the minister's Lok Sabha reply, February 2026](https://telanganatoday.com/pothole-related-deaths-rise-53-per-cent-in-five-years-centre-tells-parliament)
