import os
import re
import time
from datetime import datetime, timedelta, timezone

import pymysql
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv


# Load .env automatically when running locally.
# Render uses its Environment Variables instead.
load_dotenv()


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Construction Worker Safety Dashboard",
    page_icon="👷",
    layout="wide",
)


# ==========================================================
# AUTHORISED ACCESS LOGIN
# ==========================================================

DASHBOARD_PASSWORD = "password"

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False


def show_login_page():
    st.markdown(
        """
        <div style="
            max-width: 520px;
            margin: 80px auto 0 auto;
            padding: 36px;
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            background: white;
            box-shadow: 0 8px 28px rgba(0,0,0,0.08);
            text-align: center;
        ">
            <div style="font-size: 52px;">👷🔒</div>
            <h1 style="margin-bottom: 6px;">
                Construction Worker Safety Dashboard
            </h1>
            <p style="color: #6b7280; margin-top: 0;">
                Authorised personnel only
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    _, centre, _ = st.columns([1, 1.3, 1])

    with centre:
        password_input = st.text_input(
            "Password",
            type="password",
            placeholder="Enter dashboard password",
            key="dashboard_password_input",
        )

        login_button = st.button(
            "🔐 Login",
            use_container_width=True,
            type="primary",
        )

        st.caption("Password is password for teacher marking")

        if login_button:
            if password_input == DASHBOARD_PASSWORD:
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Incorrect password. Access denied.")


if not st.session_state.authenticated:
    show_login_page()
    st.stop()


# ==========================================================
# TIMEZONE
# ==========================================================

SG_TIME = timezone(timedelta(hours=8))


# ==========================================================
# IMU CLASSIFICATION THRESHOLDS
# ==========================================================

STANDING_ACC = 1.05
WALKING_ACC = 1.30
RUNNING_ACC = 2.20

NEARMISS_ACC = 2.20
STF_ACC = 3.00
FFH_ACC = 4.50

NEARMISS_GYRO = 300.0
STF_GYRO = 500.0
FFH_GYRO = 700.0

FREEFALL_ACC = 0.50
FREEFALL_LOOKBACK_SECONDS = 1.5

# IMPORTANT:
# This must match ble_to_mysql.py so the dashboard counts the
# same alert events that the Discord bot would send.
ALERT_COOLDOWN_SECONDS = 10


# ==========================================================
# MYSQL CONNECTION
# ==========================================================


def _mysql_config():
    """
    Render: reads MYSQL_* environment variables.
    Local fallback: uses .streamlit/secrets.toml if environment
    variables are not present.
    """
    if os.getenv("MYSQL_HOST"):
        return {
            "host": os.environ["MYSQL_HOST"],
            "port": int(os.getenv("MYSQL_PORT", "3306")),
            "user": os.environ["MYSQL_USER"],
            "password": os.environ["MYSQL_PASSWORD"],
            "database": os.getenv("MYSQL_DATABASE", "sensordb"),
        }

    # Local Streamlit fallback
    return {
        "host": st.secrets["mysql"]["host"],
        "port": int(st.secrets["mysql"]["port"]),
        "user": st.secrets["mysql"]["user"],
        "password": st.secrets["mysql"]["password"],
        "database": st.secrets["mysql"]["database"],
    }


def get_connection():
    """
    Create a fresh Aiven/MySQL connection.
    Retries briefly so a temporary network hiccup does not crash
    the entire Streamlit page.
    """
    config = _mysql_config()
    last_error = None

    for attempt in range(3):
        try:
            return pymysql.connect(
                host=config["host"],
                port=config["port"],
                user=config["user"],
                password=config["password"],
                database=config["database"],
                charset="utf8mb4",
                connect_timeout=15,
                read_timeout=20,
                write_timeout=20,
                autocommit=False,
            )
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(1.5)

    raise last_error


# ==========================================================
# VALIDATE TABLE NAME
# ==========================================================


def validate_table_name(table_name):
    if not re.fullmatch(r"[A-Za-z0-9_]+", table_name):
        raise ValueError(f"Invalid table name: {table_name}")


# ==========================================================
# WORKER REGISTRY
# ==========================================================


def initialise_worker_registry():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS worker_registry (
            id INT AUTO_INCREMENT PRIMARY KEY,
            worker_code VARCHAR(20) NOT NULL UNIQUE,
            device_name VARCHAR(50) NOT NULL UNIQUE,
            table_name VARCHAR(64) NOT NULL UNIQUE,
            active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at DATETIME(6) DEFAULT CURRENT_TIMESTAMP(6)
        )
        """
    )

    original_workers = [
        ("AA", "NESSO_AA", "aa"),
        ("CK", "NESSO_CK", "ck"),
        ("AJ", "NESSO_AJ", "aj"),
    ]

    cursor.executemany(
        """
        INSERT IGNORE INTO worker_registry
            (worker_code, device_name, table_name, active)
        VALUES (%s, %s, %s, TRUE)
        """,
        original_workers,
    )

    # Automatically make sure every registered worker has a
    # sensor table. This makes a brand-new Aiven database ready
    # without needing to manually create aa / aj / ck.
    cursor.execute(
        """
        SELECT table_name
        FROM worker_registry
        """
    )

    for row in cursor.fetchall():
        table_name = row[0]
        validate_table_name(table_name)

        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS `{table_name}` (
                id INT AUTO_INCREMENT PRIMARY KEY,
                reading_time DATETIME(6),
                accel_x FLOAT,
                accel_y FLOAT,
                accel_z FLOAT,
                gyro_x FLOAT,
                gyro_y FLOAT,
                gyro_z FLOAT
            )
            """
        )

    connection.commit()
    cursor.close()
    connection.close()



def get_workers():
    connection = get_connection()
    cursor = connection.cursor(pymysql.cursors.DictCursor)

    cursor.execute(
        """
        SELECT worker_code, device_name, table_name
        FROM worker_registry
        WHERE active = TRUE
        ORDER BY worker_code
        """
    )

    rows = cursor.fetchall()
    cursor.close()
    connection.close()

    workers = {}

    for row in rows:
        workers[f"Worker {row['worker_code']}"] = {
            "code": row["worker_code"],
            "device": row["device_name"],
            "table": row["table_name"],
        }

    return workers



def add_worker(worker_code):
    worker_code = worker_code.strip().upper()

    if not re.fullmatch(r"[A-Z0-9_]{2,20}", worker_code):
        raise ValueError(
            "Worker code must contain 2-20 letters, numbers or underscores only."
        )

    device_name = f"NESSO_{worker_code}"
    table_name = worker_code.lower()
    validate_table_name(table_name)

    connection = get_connection()
    cursor = connection.cursor(pymysql.cursors.DictCursor)

    try:
        cursor.execute(
            """
            SELECT worker_code, device_name, table_name, active
            FROM worker_registry
            WHERE worker_code = %s
            """,
            (worker_code,),
        )

        existing = cursor.fetchone()

        if existing and existing["active"]:
            raise ValueError(f"Worker {worker_code} already exists.")

        if existing:
            old_table = existing["table_name"]
            old_device = existing["device_name"]
            validate_table_name(old_table)

            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS `{old_table}` (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    reading_time DATETIME(6),
                    accel_x FLOAT,
                    accel_y FLOAT,
                    accel_z FLOAT,
                    gyro_x FLOAT,
                    gyro_y FLOAT,
                    gyro_z FLOAT
                )
                """
            )

            cursor.execute(
                """
                UPDATE worker_registry
                SET active = TRUE
                WHERE worker_code = %s
                """,
                (worker_code,),
            )

            connection.commit()
            return worker_code, old_device, old_table, True

        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS `{table_name}` (
                id INT AUTO_INCREMENT PRIMARY KEY,
                reading_time DATETIME(6),
                accel_x FLOAT,
                accel_y FLOAT,
                accel_z FLOAT,
                gyro_x FLOAT,
                gyro_y FLOAT,
                gyro_z FLOAT
            )
            """
        )

        cursor.execute(
            """
            INSERT INTO worker_registry
                (worker_code, device_name, table_name, active)
            VALUES (%s, %s, %s, TRUE)
            """,
            (worker_code, device_name, table_name),
        )

        connection.commit()
        return worker_code, device_name, table_name, False

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()



def remove_worker(worker_code):
    worker_code = worker_code.strip().upper()

    connection = get_connection()
    cursor = connection.cursor(pymysql.cursors.DictCursor)

    try:
        cursor.execute(
            """
            SELECT worker_code, device_name, table_name, active
            FROM worker_registry
            WHERE worker_code = %s
            """,
            (worker_code,),
        )

        worker = cursor.fetchone()

        if worker is None:
            raise ValueError(f"Worker {worker_code} does not exist.")

        if not worker["active"]:
            raise ValueError(f"Worker {worker_code} is already removed.")

        cursor.execute(
            """
            UPDATE worker_registry
            SET active = FALSE
            WHERE worker_code = %s
            """,
            (worker_code,),
        )

        connection.commit()

        return (
            worker["worker_code"],
            worker["device_name"],
            worker["table_name"],
        )

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


# ==========================================================
# DATA LOADING
# ==========================================================


def get_available_dates(table_name):
    validate_table_name(table_name)

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        f"""
        SELECT DISTINCT DATE(reading_time)
        FROM `{table_name}`
        WHERE reading_time IS NOT NULL
        ORDER BY DATE(reading_time) DESC
        """
    )

    rows = cursor.fetchall()
    cursor.close()
    connection.close()

    return [row[0] for row in rows if row[0] is not None]



def get_all_available_dates(workers):
    dates = set()

    for config in workers.values():
        try:
            dates.update(get_available_dates(config["table"]))
        except Exception:
            pass

    return sorted(dates, reverse=True)



def load_data(table_name, selected_date):
    validate_table_name(table_name)

    connection = get_connection()
    cursor = connection.cursor(pymysql.cursors.DictCursor)

    start_time = datetime.combine(selected_date, datetime.min.time())
    end_time = start_time + timedelta(days=1)

    cursor.execute(
        f"""
        SELECT
            id,
            reading_time,
            accel_x,
            accel_y,
            accel_z,
            gyro_x,
            gyro_y,
            gyro_z
        FROM `{table_name}`
        WHERE reading_time >= %s
          AND reading_time < %s
        ORDER BY reading_time ASC
        """,
        (start_time, end_time),
    )

    rows = cursor.fetchall()
    cursor.close()
    connection.close()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["reading_time"] = pd.to_datetime(df["reading_time"])

    numeric_columns = [
        "accel_x",
        "accel_y",
        "accel_z",
        "gyro_x",
        "gyro_y",
        "gyro_z",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df.dropna(subset=numeric_columns)


# ==========================================================
# SENSOR ANALYSIS
# ==========================================================


def calculate_magnitudes(df):
    df = df.copy()

    df["accel_magnitude"] = np.sqrt(
        df["accel_x"] ** 2
        + df["accel_y"] ** 2
        + df["accel_z"] ** 2
    )

    df["gyro_magnitude"] = np.sqrt(
        df["gyro_x"] ** 2
        + df["gyro_y"] ** 2
        + df["gyro_z"] ** 2
    )

    return df



def classify_events(df):
    df = df.copy()

    acc = df["accel_magnitude"]
    gyro = df["gyro_magnitude"]

    # Default normal movement for values above walking threshold.
    df["event"] = "Running"

    df.loc[acc <= STANDING_ACC, "event"] = "Standing"

    df.loc[
        (acc > STANDING_ACC) & (acc <= WALKING_ACC),
        "event",
    ] = "Walking"

    df.loc[
        (acc > WALKING_ACC) & (acc < NEARMISS_ACC),
        "event",
    ] = "Running"

    near_miss = (
        (acc >= NEARMISS_ACC)
        & (gyro >= NEARMISS_GYRO)
    )
    df.loc[near_miss, "event"] = "Near Miss"

    stf = (
        (acc >= STF_ACC)
        & (gyro >= STF_GYRO)
    )
    df.loc[stf, "event"] = "Slip / Trip / Fall"

    df["freefall"] = acc < FREEFALL_ACC

    recent_freefall = []
    last_freefall_time = None

    for _, row in df.iterrows():
        current_time = row["reading_time"]

        if row["freefall"]:
            last_freefall_time = current_time

        detected = False

        if last_freefall_time is not None:
            difference = (current_time - last_freefall_time).total_seconds()
            detected = 0 <= difference <= FREEFALL_LOOKBACK_SECONDS

        recent_freefall.append(detected)

    df["recent_freefall"] = recent_freefall

    ffh = (
        (acc >= FFH_ACC)
        & (df["recent_freefall"] | (gyro >= FFH_GYRO))
    )
    df.loc[ffh, "event"] = "Fall From Height"

    return df



def create_event_log(df):
    """
    Replays the SAME alert decision logic used by the Discord bot.

    Discord behaviour:
    - First abnormal event -> alert
    - Within 10 seconds -> suppress same/lower severity
    - Within 10 seconds -> allow higher-severity escalation
    - After 10 seconds -> allow a new alert

    This means the dashboard's Near Miss / STF / FFH counts and
    event history follow the Discord alert logic instead of
    counting every threshold crossing.
    """

    severity = {
        "Near Miss": 1,
        "Slip / Trip / Fall": 2,
        "Fall From Height": 3,
    }

    if df.empty:
        return pd.DataFrame()

    # Data should already be sorted, but enforce it so the replay
    # always follows the same chronological order as live BLE data.
    ordered_df = df.sort_values(
        "reading_time",
        ascending=True,
    )

    alert_indices = []

    last_alert_time = None
    last_alert_severity = 0

    for index, row in ordered_df.iterrows():
        event = row["event"]

        if event not in severity:
            continue

        event_severity = severity[event]
        timestamp = row["reading_time"]

        send_alert = False

        # First abnormal event.
        if last_alert_time is None:
            send_alert = True

        else:
            seconds_since_alert = (
                timestamp - last_alert_time
            ).total_seconds()

            # Same rule as ble_to_mysql.py:
            # after the cooldown, a new event can alert.
            if seconds_since_alert >= ALERT_COOLDOWN_SECONDS:
                send_alert = True

            # During cooldown, only a MORE serious event
            # is allowed through.
            elif event_severity > last_alert_severity:
                send_alert = True

        if send_alert:
            alert_indices.append(index)
            last_alert_time = timestamp
            last_alert_severity = event_severity

    if not alert_indices:
        return ordered_df.iloc[0:0].copy()

    event_log = ordered_df.loc[alert_indices].copy()

    # Helpful name for display/debugging.
    event_log["discord_equivalent_alert"] = True

    return event_log



def process_worker(table_name, selected_date):
    df = load_data(table_name, selected_date)

    if df.empty:
        return df, pd.DataFrame()

    df = calculate_magnitudes(df)
    df = classify_events(df)
    event_log = create_event_log(df)

    return df, event_log



def downsample(df, maximum_points=5000):
    if len(df) <= maximum_points:
        return df

    step = int(np.ceil(len(df) / maximum_points))
    return df.iloc[::step].copy()


# ==========================================================
# INCIDENT TREND ANALYSIS
# ==========================================================


def get_hourly_time_index(date_value):
    """
    Creates hourly time buckets for the selected day.

    Live Today:
    midnight -> current hour

    History:
    midnight -> 23:00
    """
    start = pd.Timestamp(
        datetime.combine(
            date_value,
            datetime.min.time(),
        )
    )

    if date_value == today:
        current_time = datetime.now(SG_TIME).replace(tzinfo=None)
        end = pd.Timestamp(current_time).floor("h")
    else:
        end = start + pd.Timedelta(hours=23)

    return pd.date_range(
        start=start,
        end=end,
        freq="h",
    )


def build_worker_incident_trend(worker_results, date_value):
    """
    Builds an hourly incident-count time series for every worker.

    Uses the already Discord-synchronised event_log, so these
    numbers follow the same 10-second cooldown / escalation logic
    used elsewhere in the dashboard.
    """
    hourly_index = get_hourly_time_index(date_value)

    trend_df = pd.DataFrame(
        index=hourly_index
    )

    for worker_name, result in worker_results.items():
        _, event_log = result

        if event_log.empty:
            trend_df[worker_name] = 0
            continue

        temp = event_log.copy()

        temp["hour"] = (
            pd.to_datetime(
                temp["reading_time"]
            ).dt.floor("h")
        )

        hourly_counts = (
            temp.groupby("hour")
            .size()
            .reindex(
                hourly_index,
                fill_value=0,
            )
        )

        trend_df[worker_name] = (
            hourly_counts.astype(int)
        )

    trend_df.index.name = "Time"

    return trend_df


def build_event_type_trend(event_log, date_value):
    """
    Builds an hourly Near Miss / STF / FFH trend for one worker.
    """
    hourly_index = get_hourly_time_index(date_value)

    display_events = [
        "Near Miss",
        "STF",
        "FFH",
    ]

    if event_log.empty:
        return pd.DataFrame(
            0,
            index=hourly_index,
            columns=display_events,
        )

    temp = event_log.copy()

    temp["hour"] = (
        pd.to_datetime(
            temp["reading_time"]
        ).dt.floor("h")
    )

    temp["event_display"] = (
        temp["event"].replace(
            {
                "Slip / Trip / Fall": "STF",
                "Fall From Height": "FFH",
            }
        )
    )

    trend_df = (
        temp.groupby(
            [
                "hour",
                "event_display",
            ]
        )
        .size()
        .unstack(
            fill_value=0
        )
        .reindex(
            hourly_index,
            fill_value=0,
        )
    )

    for event_name in display_events:
        if event_name not in trend_df.columns:
            trend_df[event_name] = 0

    trend_df = trend_df[
        display_events
    ].astype(int)

    trend_df.index.name = "Time"

    return trend_df



def display_status(status):
    if status == "Fall From Height":
        st.error("🚨 FALL FROM HEIGHT")
    elif status == "Slip / Trip / Fall":
        st.error("🔴 SLIP / TRIP / FALL")
    elif status == "Near Miss":
        st.warning("🟠 NEAR MISS")
    elif status == "Running":
        st.info("🏃 RUNNING")
    elif status == "Walking":
        st.success("🚶 WALKING")
    else:
        st.success("🟢 STANDING")


# ==========================================================
# STARTUP
# ==========================================================

try:
    initialise_worker_registry()
except Exception as error:
    st.error(f"Database setup error: {error}")
    st.stop()


st.title("👷 Construction Worker Safety Dashboard")
st.caption(
    "Live IMU monitoring, activity classification and worker safety-event detection"
)


# ==========================================================
# SIDEBAR - ADD / REMOVE WORKER
# ==========================================================

st.sidebar.header("Dashboard Controls")

if st.sidebar.button(
    "🔒 Logout",
    use_container_width=True,
):
    st.session_state.authenticated = False
    st.rerun()


with st.sidebar.expander("➕ Add Worker"):
    st.caption(
        "Example: entering BB creates NESSO_BB and MySQL table bb."
    )

    with st.form("add_worker_form"):
        new_worker = st.text_input(
            "Worker Code",
            placeholder="Example: BB",
        )
        add_button = st.form_submit_button(
            "Add Worker",
            use_container_width=True,
        )

    if add_button:
        try:
            code, device, table, reactivated = add_worker(new_worker)

            if reactivated:
                st.success(f"Worker {code} reactivated.")
            else:
                st.success(f"Worker {code} added.")

            st.write(f"BLE Device: `{device}`")
            st.write(f"MySQL Table: `{table}`")
            st.rerun()

        except Exception as error:
            st.error(str(error))


try:
    WORKERS = get_workers()
except Exception as error:
    st.error(f"Could not load workers: {error}")
    st.stop()


with st.sidebar.expander("➖ Remove Worker"):
    if not WORKERS:
        st.info("There are no active workers.")
    else:
        removable_workers = list(WORKERS.keys())

        with st.form("remove_worker_form"):
            remove_selection = st.selectbox(
                "Worker to Remove",
                removable_workers,
            )

            st.caption(
                "The worker is disabled, but their MySQL table and historical data are kept."
            )

            confirm_remove = st.checkbox(
                "I understand the worker will stop live monitoring."
            )

            remove_button = st.form_submit_button(
                "Remove Worker",
                use_container_width=True,
            )

        if remove_button:
            if not confirm_remove:
                st.warning("Tick the confirmation box first.")
            else:
                try:
                    worker_code = WORKERS[remove_selection]["code"]
                    code, device, table = remove_worker(worker_code)

                    st.success(f"Worker {code} removed from live monitoring.")
                    st.info(
                        f"Table `{table}` was NOT deleted. Historical data is preserved."
                    )
                    st.rerun()

                except Exception as error:
                    st.error(str(error))


# Reload after any registry changes.
WORKERS = get_workers()


# ==========================================================
# WORKER / VIEW SELECTION
# ==========================================================

worker_options = ["All Workers"] + list(WORKERS.keys())

selected_worker = st.sidebar.selectbox(
    "Select Worker",
    worker_options,
    index=0,
)

view_mode = st.sidebar.radio(
    "View",
    ["🔴 Live Today", "📅 View History"],
    index=0,
)


today = datetime.now(SG_TIME).date()


if view_mode == "🔴 Live Today":
    selected_date = today
    st.sidebar.success(f"Live Date: {today.strftime('%d %b %Y')}")
    st.sidebar.caption("Refreshes automatically every 5 seconds.")

else:
    if selected_worker == "All Workers":
        available_dates = get_all_available_dates(WORKERS)
    else:
        available_dates = get_available_dates(
            WORKERS[selected_worker]["table"]
        )

    history_dates = [date for date in available_dates if date < today]

    if not history_dates:
        st.sidebar.warning("No historical dates available.")
        st.stop()

    selected_date = st.sidebar.selectbox(
        "Select Previous Day",
        history_dates,
        format_func=lambda date: date.strftime("%d %b %Y"),
    )


with st.sidebar.expander("⚙️ Detection Thresholds"):
    st.write(f"Standing ≤ {STANDING_ACC:.2f} g")
    st.write(f"Walking ≤ {WALKING_ACC:.2f} g")
    st.write(f"Running starts > {WALKING_ACC:.2f} g")
    st.write(
        f"Near Miss ≥ {NEARMISS_ACC:.2f} g + {NEARMISS_GYRO:.0f} °/s"
    )
    st.write(f"STF ≥ {STF_ACC:.2f} g + {STF_GYRO:.0f} °/s")
    st.write(
        f"FFH ≥ {FFH_ACC:.2f} g + free-fall evidence or {FFH_GYRO:.0f} °/s"
    )
    st.caption(
        f"Safety-event counts follow the Discord bot: "
        f"{ALERT_COOLDOWN_SECONDS}s cooldown with immediate "
        f"higher-severity escalation."
    )


# ==========================================================
# ALL WORKERS DASHBOARD
# ==========================================================


def display_all_workers():
    st.subheader("👥 All Workers Overview")

    if view_mode == "🔴 Live Today":
        st.success("● LIVE SUPERVISOR VIEW")
    else:
        st.info(f"📅 {selected_date.strftime('%d %b %Y')}")

    if not WORKERS:
        st.warning("No active workers. Use ➕ Add Worker to add one.")
        return

    worker_results = {}
    total_readings = 0
    total_near = 0
    total_stf = 0
    total_ffh = 0
    all_events = []

    for worker_name, config in WORKERS.items():
        try:
            df, event_log = process_worker(
                config["table"],
                selected_date,
            )
        except Exception as error:
            print(f"{worker_name}: {error}")
            df = pd.DataFrame()
            event_log = pd.DataFrame()

        worker_results[worker_name] = (df, event_log)
        total_readings += len(df)

        if not event_log.empty:
            total_near += int(
                (event_log["event"] == "Near Miss").sum()
            )
            total_stf += int(
                (event_log["event"] == "Slip / Trip / Fall").sum()
            )
            total_ffh += int(
                (event_log["event"] == "Fall From Height").sum()
            )

            temp = event_log.copy()
            temp["Worker"] = worker_name
            all_events.append(temp)

    st.markdown("### Site Safety Summary")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Active Workers", len(WORKERS))
    col2.metric("Sensor Readings", f"{total_readings:,}")
    col3.metric("🟠 Near Miss", total_near)
    col4.metric("🔴 STF", total_stf)
    col5.metric("🚨 FFH", total_ffh)

    st.divider()
    st.markdown("### Worker Status")

    worker_names = list(WORKERS.keys())

    for start in range(0, len(worker_names), 3):
        row_workers = worker_names[start : start + 3]
        columns = st.columns(len(row_workers))

        for column, worker_name in zip(columns, row_workers):
            df, event_log = worker_results[worker_name]
            config = WORKERS[worker_name]

            with column:
                st.markdown(f"### 👷 {worker_name}")
                st.caption(config["device"])

                if df.empty:
                    st.info("⚪ No Data")
                    st.caption("Sensor may be offline or no readings exist for this date.")
                    continue

                latest = df.iloc[-1]
                display_status(latest["event"])

                st.metric(
                    "Acceleration",
                    f"{latest['accel_magnitude']:.2f} g",
                )
                st.metric(
                    "Gyroscope",
                    f"{latest['gyro_magnitude']:.1f} °/s",
                )

                if event_log.empty:
                    near_count = 0
                    stf_count = 0
                    ffh_count = 0
                else:
                    near_count = int(
                        (event_log["event"] == "Near Miss").sum()
                    )
                    stf_count = int(
                        (event_log["event"] == "Slip / Trip / Fall").sum()
                    )
                    ffh_count = int(
                        (event_log["event"] == "Fall From Height").sum()
                    )

                st.write(f"🟠 Near Miss: **{near_count}**")
                st.write(f"🔴 STF: **{stf_count}**")
                st.write(f"🚨 FFH: **{ffh_count}**")
                st.caption(
                    "Last Reading: "
                    + latest["reading_time"].strftime("%H:%M:%S")
                )

    st.divider()
    st.markdown("### Worker Comparison")

    comparison = []

    for worker_name in WORKERS:
        df, event_log = worker_results[worker_name]

        if df.empty:
            comparison.append(
                {
                    "Worker": worker_name,
                    "Status": "No Data",
                    "Readings": 0,
                    "Near Miss": 0,
                    "STF": 0,
                    "FFH": 0,
                }
            )
            continue

        latest = df.iloc[-1]

        if event_log.empty:
            near_count = 0
            stf_count = 0
            ffh_count = 0
        else:
            near_count = int(
                (event_log["event"] == "Near Miss").sum()
            )
            stf_count = int(
                (event_log["event"] == "Slip / Trip / Fall").sum()
            )
            ffh_count = int(
                (event_log["event"] == "Fall From Height").sum()
            )

        comparison.append(
            {
                "Worker": worker_name,
                "Status": latest["event"],
                "Readings": len(df),
                "Near Miss": near_count,
                "STF": stf_count,
                "FFH": ffh_count,
            }
        )

    comparison_df = pd.DataFrame(comparison)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
    )

    if not comparison_df.empty:
        event_chart = comparison_df[
            ["Worker", "Near Miss", "STF", "FFH"]
        ].set_index("Worker")

        st.markdown("### Events by Worker")
        st.bar_chart(event_chart)

    # ======================================================
    # INCIDENTS OVER TIME - ALL WORKERS
    # ======================================================

    st.markdown("### 📈 Incidents Over Time by Worker")

    worker_incident_trend = (
        build_worker_incident_trend(
            worker_results,
            selected_date,
        )
    )

    if (
        worker_incident_trend.empty
        or worker_incident_trend.to_numpy().sum() == 0
    ):
        st.info(
            "No Discord-synced safety incidents "
            "to plot for this date."
        )
    else:
        st.line_chart(
            worker_incident_trend,
            height=380,
        )

        st.caption(
            "Hourly Discord-synced incident count for each worker. "
            "Peaks indicate periods with higher safety-event activity "
            "and can help supervisors identify higher-risk workers "
            "or time periods."
        )

    st.markdown("### ⚠️ Discord-Synced Site Event History")

    if not all_events:
        st.success("No abnormal safety events detected.")
    else:
        all_event_df = pd.concat(all_events, ignore_index=True)
        all_event_df = all_event_df[
            [
                "Worker",
                "reading_time",
                "event",
                "accel_magnitude",
                "gyro_magnitude",
            ]
        ]

        all_event_df["accel_magnitude"] = all_event_df[
            "accel_magnitude"
        ].round(2)
        all_event_df["gyro_magnitude"] = all_event_df[
            "gyro_magnitude"
        ].round(2)

        all_event_df = all_event_df.sort_values(
            "reading_time",
            ascending=False,
        )

        st.dataframe(
            all_event_df,
            use_container_width=True,
            hide_index=True,
        )


# ==========================================================
# SINGLE WORKER DASHBOARD
# ==========================================================


def display_single_worker():
    config = WORKERS[selected_worker]

    try:
        df, event_log = process_worker(
            config["table"],
            selected_date,
        )
    except Exception as error:
        st.error(f"Database error: {error}")
        return

    if df.empty:
        st.info(
            "No sensor readings available for this worker on this date."
        )
        return

    latest = df.iloc[-1]

    st.subheader(f"👷 {selected_worker}")
    st.caption(
        f"BLE Device: {config['device']}  |  MySQL Table: {config['table']}"
    )

    if view_mode == "🔴 Live Today":
        st.success("● LIVE MONITORING")
    else:
        st.info(f"📅 {selected_date.strftime('%d %b %Y')}")

    display_status(latest["event"])
    st.caption(f"Latest Reading: {latest['reading_time']}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Acceleration",
        f"{latest['accel_magnitude']:.2f} g",
    )
    col2.metric(
        "Gyroscope",
        f"{latest['gyro_magnitude']:.2f} °/s",
    )
    col3.metric("Readings", f"{len(df):,}")
    col4.metric("Reading ID", int(latest["id"]))

    if event_log.empty:
        near_count = 0
        stf_count = 0
        ffh_count = 0
    else:
        near_count = int((event_log["event"] == "Near Miss").sum())
        stf_count = int(
            (event_log["event"] == "Slip / Trip / Fall").sum()
        )
        ffh_count = int(
            (event_log["event"] == "Fall From Height").sum()
        )

    st.markdown("### Safety Events")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🟠 Near Miss", near_count)
    col2.metric("🔴 STF", stf_count)
    col3.metric("🚨 FFH", ffh_count)
    col4.metric("Total Events", near_count + stf_count + ffh_count)

    # ======================================================
    # INCIDENTS OVER TIME - INDIVIDUAL WORKER
    # ======================================================

    st.markdown("### 📈 Incident Trend Over Time")

    event_type_trend = (
        build_event_type_trend(
            event_log,
            selected_date,
        )
    )

    if (
        event_type_trend.empty
        or event_type_trend.to_numpy().sum() == 0
    ):
        st.info(
            "No Discord-synced safety incidents "
            "to plot for this worker on this date."
        )
    else:
        st.line_chart(
            event_type_trend,
            height=350,
        )

        st.caption(
            "Hourly Near Miss, STF and FFH incidents. "
            "This highlights when abnormal safety events "
            "were concentrated during the selected day."
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 Acceleration",
            "🔄 Gyroscope",
            "⚠️ Discord-Synced Events",
            "📋 Raw Data",
        ]
    )

    graph_df = downsample(df)

    with tab1:
        st.subheader("Acceleration X / Y / Z")

        acceleration_chart = graph_df[
            [
                "reading_time",
                "accel_x",
                "accel_y",
                "accel_z",
            ]
        ].set_index("reading_time")

        st.line_chart(acceleration_chart, height=400)

        st.subheader("Acceleration Magnitude")

        accel_magnitude_chart = graph_df[
            ["reading_time", "accel_magnitude"]
        ].set_index("reading_time")

        st.line_chart(accel_magnitude_chart, height=300)

    with tab2:
        st.subheader("Gyroscope X / Y / Z")

        gyro_chart = graph_df[
            [
                "reading_time",
                "gyro_x",
                "gyro_y",
                "gyro_z",
            ]
        ].set_index("reading_time")

        st.line_chart(gyro_chart, height=400)

        st.subheader("Gyroscope Magnitude")

        gyro_magnitude_chart = graph_df[
            ["reading_time", "gyro_magnitude"]
        ].set_index("reading_time")

        st.line_chart(gyro_magnitude_chart, height=300)

    with tab3:
        if event_log.empty:
            st.success("No abnormal safety events detected.")
        else:
            event_display = event_log[
                [
                    "reading_time",
                    "event",
                    "accel_magnitude",
                    "gyro_magnitude",
                ]
            ].copy()

            event_display["accel_magnitude"] = event_display[
                "accel_magnitude"
            ].round(2)
            event_display["gyro_magnitude"] = event_display[
                "gyro_magnitude"
            ].round(2)

            event_display = event_display.sort_values(
                "reading_time",
                ascending=False,
            )

            st.dataframe(
                event_display,
                use_container_width=True,
                hide_index=True,
            )

    with tab4:
        raw_df = df[
            [
                "id",
                "reading_time",
                "accel_x",
                "accel_y",
                "accel_z",
                "accel_magnitude",
                "gyro_x",
                "gyro_y",
                "gyro_z",
                "gyro_magnitude",
                "event",
            ]
        ].copy()

        raw_df = raw_df.sort_values(
            "reading_time",
            ascending=False,
        )

        st.dataframe(
            raw_df,
            use_container_width=True,
            hide_index=True,
        )


# ==========================================================
# ROUTER / LIVE REFRESH
# ==========================================================


def show_dashboard():
    if selected_worker == "All Workers":
        display_all_workers()
    else:
        display_single_worker()


if view_mode == "🔴 Live Today":

    @st.fragment(run_every="5s")
    def live_dashboard():
        show_dashboard()

    live_dashboard()

else:
    show_dashboard()
