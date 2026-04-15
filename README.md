# 🚗 SwiftRide — Uber-like Rideshare Platform with Federated Learning

A full-stack rideshare system with two React Native Android apps and a Python
FastAPI backend that uses **Flower (flwr)** Federated Learning to train
surge/ETA/demand models — without raw user data ever leaving the device.

---

## 📁 Repository Structure

```
rideshare/
├── passenger-app/               # React Native — Passenger (green theme)
│   ├── App.js
│   ├── src/
│   │   ├── store/               # Redux Toolkit slices
│   │   │   └── slices/
│   │   │       ├── authSlice.js
│   │   │       ├── rideSlice.js
│   │   │       └── locationSlice.js
│   │   ├── services/
│   │   │   ├── api.js           # Axios + JWT interceptors
│   │   │   └── SocketContext.js # Socket.IO real-time events
│   │   ├── navigation/          # React Navigation stack + tabs
│   │   ├── screens/
│   │   │   ├── auth/            # Splash, Login, Register, OTP
│   │   │   └── main/            # Home, Booking, ActiveRide, Completed, History, Profile
│   │   └── utils/mapStyles.js   # Dark Google Maps style
│   └── package.json
│
├── driver-app/                  # React Native — Driver (orange theme)
│   ├── App.js
│   ├── src/
│   │   ├── store/slices/
│   │   │   ├── authSlice.js
│   │   │   ├── driverSlice.js
│   │   │   └── earningsSlice.js
│   │   ├── services/
│   │   │   ├── api.js
│   │   │   └── DriverSocketContext.js
│   │   ├── navigation/
│   │   └── screens/
│   │       ├── auth/            # Splash, Login, Register + vehicle, Documents
│   │       └── main/            # DriverHome, IncomingRideModal, ActiveRide,
│   │                            #   RideCompleted, Earnings, Profile
│   └── package.json
│
└── backend/                     # Python FastAPI + Flower FL
    ├── main.py                  # ASGI app — FastAPI + Socket.IO
    ├── requirements.txt
    ├── Dockerfile
    ├── docker-compose.yml
    ├── alembic.ini
    ├── run_fl_simulation.py     # Standalone FL training runner
    └── app/
        ├── config.py            # Pydantic settings
        ├── database.py          # SQLAlchemy engine
        ├── models/models.py     # DB models (Passenger, Driver, Ride, …)
        ├── api/
        │   ├── auth.py          # Register, login, OTP
        │   ├── rides.py         # Full ride lifecycle
        │   ├── drivers.py       # Driver profile, earnings, location
        │   ├── passengers.py    # Passenger profile, payment
        │   └── admin.py         # Admin dashboard endpoints
        ├── services/
        │   ├── auth_utils.py    # JWT, bcrypt, FastAPI dependencies
        │   ├── pricing_service.py  # Haversine fare + surge calc
        │   ├── matching_service.py # Nearest-driver dispatch cascade
        │   ├── socket_manager.py   # Socket.IO event handlers
        │   └── fl_coordinator.py   # FL lifecycle + inference API
        └── fl/
            ├── models.py        # SurgePredictionNet, ETAPredictionNet,
            │                    #   DemandHeatmapNet (PyTorch)
            ├── dataset.py       # Privacy-preserving local datasets
            ├── fl_client.py     # Flower NumPyClient (SurgeClient,
            │                    #   ETAClient, DemandHeatmapClient)
            ├── fl_server.py     # SwiftRideStrategy (FedAvg + cosine LR)
            └── fl_simulation.py # In-process simulation helper
```

---

## 🧠 Federated Learning Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    FL Server  (backend)                          │
│                                                                  │
│   SwiftRideStrategy (FedAvg + cosine LR + checkpointing)        │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│   │ SurgeNet     │  │ ETANet       │  │ DemandHeatmapNet     │  │
│   │ 8→64→32→1   │  │ 10→128→64→1 │  │ 261→256→256          │  │
│   └──────────────┘  └──────────────┘  └──────────────────────┘  │
└───────────┬──────────────────────┬──────────────────────────────┘
            │  parameter updates   │  parameter updates
            │  (gradients only)    │  (gradients only)
   ┌────────▼────────┐    ┌────────▼────────┐    ┌────────────────┐
   │ Driver Client A │    │ Driver Client B │    │ Driver Client C│
   │                 │    │                 │    │                │
   │ Local dataset   │    │ Local dataset   │    │ Local dataset  │
   │ (ride history)  │    │ (ride history)  │    │ (ride history) │
   │                 │    │                 │    │                │
   │ Local training  │    │ Local training  │    │ Local training │
   │ (never shared)  │    │ (never shared)  │    │ (never shared) │
   └─────────────────┘    └─────────────────┘    └────────────────┘

   Raw trip data NEVER leaves the device.
   Only model weight deltas are aggregated.
```

### Three FL Models

| Model | Inputs | Output | Loss |
|-------|--------|--------|------|
| `SurgePredictionNet` | 8 features: hour, day, zone, active rides, drivers, weather | Surge ×1.0–3.0 | MSELoss |
| `ETAPredictionNet` | 10 features: distance, turns, hour, rush, coords | ETA (minutes) | HuberLoss(δ=5) |
| `DemandHeatmapNet` | 261: 16×16 history grid + 5 time features | 16×16 demand heatmap | KLDivLoss |

---

## 📱 Passenger App Features

| Screen | Features |
|--------|---------|
| **Splash** | Animated logo entrance |
| **Login** | Phone+password, OTP option |
| **Register** | Name, phone, email, password |
| **OTP** | 6-box animated input, auto-focus, resend |
| **Home** | Dark Google Maps, bottom sheet, quick actions, recent places |
| **Ride Booking** | Pickup/destination inputs, route preview, 4 ride types (Economy/Comfort/XL/Black), fare breakdown |
| **Active Ride** | Live driver tracking on map, ETA bar, driver card, call/message, cancel |
| **Ride Completed** | ✅ Fare breakdown, star rating, tip selection ($0/$1/$2/$5) |
| **Activity** | Trip history with status badges, pull-to-refresh |
| **Profile** | Swift Wallet, saved places, payment methods, stats |

---

## 🚗 Driver App Features

| Screen | Features |
|--------|---------|
| **Splash** | Orange-themed driver branding |
| **Login / Register** | Driver-specific auth with vehicle fields |
| **Driver Home** | Online/offline toggle, live GPS, today's stats (trips, earnings, hours), acceptance/rating metrics |
| **Incoming Ride Modal** | ⏱️ 20-second animated countdown, route preview, fare, distance-to-pickup, surge badge, accept/decline |
| **Active Ride** | 3-step progress bar (Head to pickup → Arrived → In progress), passenger card, navigate button |
| **Ride Completed** | Earnings breakdown (80/20 split), tip display |
| **Earnings** | Bar chart, period filter (Today/Week/Month/Year), promo tracker, recent trips |
| **Profile** | Vehicle card, ratings, payout settings, document status |

---

## 🔌 Real-time Socket Events

### Passenger ← Server
| Event | Payload | Trigger |
|-------|---------|---------|
| `ride:driver_found` | driver info + vehicle | Driver accepts ride |
| `ride:driver_location` | `{latitude, longitude}` | Every 5s during ride |
| `ride:driver_arrived` | — | Driver marks arrived |
| `ride:started` | — | Driver starts ride |
| `ride:completed` | `{fare}` | Driver completes ride |
| `ride:cancelled_by_driver` | — | Driver cancels |
| `ride:no_drivers` | — | No available drivers |
| `ride:eta_update` | `{eta}` | Periodic ETA update |

### Driver ← Server
| Event | Payload | Trigger |
|-------|---------|---------|
| `ride:new_request` | Full ride details | Passenger requests ride |
| `ride:request_expired` | — | 20s timeout |
| `ride:passenger_cancelled` | — | Passenger cancels |

### Driver → Server
| Event | Payload |
|-------|---------|
| `driver:go_online` | — |
| `driver:go_offline` | — |
| `driver:location_update` | `{latitude, longitude, rideId?}` |
| `driver:arrived_at_pickup` | `{rideId}` |

---

## 🚀 Quick Start

### 1. Backend

```bash
cd backend

# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your DB credentials, API keys, etc.

# Start PostgreSQL + Redis (via Docker)
docker-compose up db redis -d

# Run database migrations
alembic upgrade head

# Start the API server
uvicorn main:socket_app --host 0.0.0.0 --port 8000 --reload

# (Optional) Run FL simulation standalone
python run_fl_simulation.py --all --clients 3 --rounds 5
```

Or run everything with Docker:
```bash
docker-compose up --build
```

### 2. Passenger App

```bash
cd passenger-app
npm install

# Add your Google Maps API key in android/app/src/main/AndroidManifest.xml

npx react-native run-android
```

### 3. Driver App

```bash
cd driver-app
npm install
npx react-native run-android
```

---

## 🗺️ API Endpoints

```
POST   /api/v1/auth/passenger/register
POST   /api/v1/auth/passenger/login
POST   /api/v1/auth/driver/register
POST   /api/v1/auth/driver/login
POST   /api/v1/auth/otp/send
POST   /api/v1/auth/otp/verify

POST   /api/v1/rides/request
POST   /api/v1/rides/estimate
GET    /api/v1/rides/history
POST   /api/v1/rides/{id}/cancel
POST   /api/v1/rides/{id}/accept
POST   /api/v1/rides/{id}/reject
POST   /api/v1/rides/{id}/start
POST   /api/v1/rides/{id}/complete
POST   /api/v1/rides/{id}/rate

GET    /api/v1/drivers/me
PATCH  /api/v1/drivers/location
PATCH  /api/v1/drivers/status
GET    /api/v1/drivers/earnings?period=week
GET    /api/v1/drivers/rides/history
GET    /api/v1/drivers/stats/today

GET    /api/v1/admin/fl/status
POST   /api/v1/admin/fl/trigger
GET    /api/v1/admin/stats
```

---

## 🔧 Environment Variables

```env
DATABASE_URL=postgresql://postgres:password@localhost:5432/rideshare_db
REDIS_URL=redis://localhost:6379/0
SECRET_KEY=your-32-char-secret-key
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=10080

GOOGLE_MAPS_API_KEY=your-key
TWILIO_ACCOUNT_SID=your-sid
TWILIO_AUTH_TOKEN=your-token
TWILIO_PHONE_NUMBER=+15551234567

FL_SERVER_ADDRESS=0.0.0.0:8080
FL_ROUNDS=10
FL_MIN_CLIENTS=2

BASE_FARE=2.50
COST_PER_KM=1.20
COST_PER_MIN=0.25
PLATFORM_FEE_PERCENTAGE=0.20
SURGE_MULTIPLIER_MAX=3.0
```

---

## 🛡️ Security Notes

- JWT tokens expire in 7 days (configurable)
- Passwords hashed with bcrypt (12 rounds)
- OTP codes expire in 10 minutes
- All endpoints protected with Bearer token auth
- Federated Learning: no raw user data ever sent to server
- Socket.IO connections authenticated via JWT

---

## 📦 Tech Stack

| Layer | Technology |
|-------|-----------|
| Passenger App | React Native 0.73, Redux Toolkit, Socket.IO, react-native-maps |
| Driver App | React Native 0.73, Redux Toolkit, Socket.IO, Vibration API |
| Backend API | FastAPI, SQLAlchemy, PostgreSQL, Redis |
| Real-time | Socket.IO (python-socketio ASGI) |
| ML / FL | PyTorch, Flower (flwr) 1.7, FedAvg strategy |
| Auth | JWT (python-jose), bcrypt (passlib) |
| Infra | Docker, Docker Compose, Alembic migrations |
