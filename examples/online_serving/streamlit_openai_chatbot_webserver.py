# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
 vLLM Chat Assistant - A Streamlit Web Interface

 A streamlined chat interface that quickly integrates
 with vLLM API server.

 Features:
 - Multiple chat sessions management
 - Streaming response display
 - Configurable API endpoint
 - Real-time chat history
 - Reasoning Display: Optional thinking process visualization
 - Parameter Visualization: Configure model inference parameters
 - History Tasks: Record of all inference tasks
 - Performance Monitoring: CPU, memory, and disk usage monitoring

 Requirements:
    pip install streamlit openai psutil

 Usage:
    # Start the app with default settings
    streamlit run streamlit_openai_chatbot_webserver.py

    # Start with custom vLLM API endpoint
    VLLM_API_BASE="http://your-server:8000/v1" \
        streamlit run streamlit_openai_chatbot_webserver.py

    # Enable debug mode
    streamlit run streamlit_openai_chatbot_webserver.py \
        --logger.level=debug
 """

import os
import time
from datetime import datetime
import psutil

import streamlit as st
from openai import OpenAI

# Get command line arguments from environment variables
openai_api_key = os.getenv("VLLM_API_KEY", "EMPTY")
openai_api_base = os.getenv("VLLM_API_BASE", "http://localhost:8000/v1")

# Initialize session states for managing chat sessions
if "sessions" not in st.session_state:
    st.session_state.sessions = {}

if "current_session" not in st.session_state:
    st.session_state.current_session = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "active_session" not in st.session_state:
    st.session_state.active_session = None

# Add new session state for reasoning
if "show_reasoning" not in st.session_state:
    st.session_state.show_reasoning = {}

# Initialize session state for API base URL
if "api_base_url" not in st.session_state:
    st.session_state.api_base_url = openai_api_base

# Initialize session state for inference parameters
if "inference_params" not in st.session_state:
    st.session_state.inference_params = {
        "temperature": 0.7,
        "max_tokens": 200,
        "top_p": 0.9,
        "top_k": 50,
        "stop": [],
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }

# Initialize session state for task history
if "task_history" not in st.session_state:
    st.session_state.task_history = []

# Initialize session state for performance monitoring
if "performance_data" not in st.session_state:
    st.session_state.performance_data = {
        "timestamp": [],
        "cpu_percent": [],
        "memory_percent": [],
        "disk_percent": [],
    }

# Initialize session state for active tab
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Chat"


def create_new_chat_session():
    """Create a new chat session with timestamp as unique identifier.

    This function initializes a new chat session by:
    1. Generating a timestamp-based session ID
    2. Creating an empty message list for the new session
    3. Setting the new session as both current and active session
    4. Resetting the messages list for the new session

    Returns:
        None

    Session State Updates:
        - sessions: Adds new empty message list with timestamp key
        - current_session: Sets to new session ID
        - active_session: Sets to new session ID
        - messages: Resets to empty list
    """
    session_id = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.sessions[session_id] = []
    st.session_state.current_session = session_id
    st.session_state.active_session = session_id
    st.session_state.messages = []


def switch_to_chat_session(session_id):
    """Switch the active chat context to a different session.

    Args:
        session_id (str): The timestamp ID of the session to switch to

    This function handles chat session switching by:
    1. Setting the specified session as current
    2. Updating the active session marker
    3. Loading the messages history from the specified session

    Session State Updates:
        - current_session: Updated to specified session_id
        - active_session: Updated to specified session_id
        - messages: Loaded from sessions[session_id]
    """
    st.session_state.current_session = session_id
    st.session_state.active_session = session_id
    st.session_state.messages = st.session_state.sessions[session_id]


def get_llm_response(messages, model, reason, content_ph=None, reasoning_ph=None):
    """Generate and stream LLM response with optional reasoning process.

    Args:
        messages (list): List of conversation message dicts with 'role' and 'content'
        model (str): The model identifier to use for generation
        reason (bool): Whether to enable and display reasoning process
        content_ph (streamlit.empty): Placeholder for streaming response content
        reasoning_ph (streamlit.empty): Placeholder for streaming reasoning process

    Returns:
        tuple: (str, str)
            - First string contains the complete response text
            - Second string contains the complete reasoning text (if enabled)

    Features:
        - Streams both reasoning and response text in real-time
        - Handles model API errors gracefully
        - Supports live updating of thinking process
        - Maintains separate content and reasoning displays
        - Uses user-configured inference parameters

    Raises:
        Exception: Wrapped in error message if API call fails

    Note:
        The function uses streamlit placeholders for live updates.
        When reason=True, the reasoning process appears above the response.
    """
    full_text = ""
    think_text = ""
    live_think = None
    
    # Get user-configured parameters
    params = st.session_state.inference_params.copy()
    params.update({"model": model, "messages": messages, "stream": True})
    
    if reason:
        params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}

    try:
        # Start timing for the task
        start_time = datetime.now()
        
        response = client.chat.completions.create(**params)
        if isinstance(response, str):
            if content_ph:
                content_ph.markdown(response)
            
            # Record task history
            end_time = datetime.now()
            task_duration = (end_time - start_time).total_seconds()
            record_task_history(start_time, end_time, task_duration, model, messages, response, params, "completed")
            
            return response, ""

        # Prepare reasoning expander above content
        if reason and reasoning_ph:
            exp = reasoning_ph.expander("💭 Thinking Process (live)", expanded=True)
            live_think = exp.empty()

        # Stream chunks
        for chunk in response:
            delta = chunk.choices[0].delta
            # Stream reasoning first
            if reason and hasattr(delta, "reasoning_content") and live_think:
                rc = delta.reasoning_content
                if rc:
                    think_text += rc
                    live_think.markdown(think_text + "▌")
            # Then stream content
            if hasattr(delta, "content") and delta.content and content_ph:
                full_text += delta.content
                content_ph.markdown(full_text + "▌")

        # Finalize displays: reasoning remains above, content below
        if reason and live_think:
            live_think.markdown(think_text)
        if content_ph:
            content_ph.markdown(full_text)
            
        # Record task history
        end_time = datetime.now()
        task_duration = (end_time - start_time).total_seconds()
        record_task_history(start_time, end_time, task_duration, model, messages, full_text, params, "completed")

        return full_text, think_text
    except Exception as e:
        st.error(f"Error details: {str(e)}")
        
        # Record task history with error
        end_time = datetime.now()
        task_duration = (end_time - start_time).total_seconds()
        record_task_history(start_time, end_time, task_duration, model, messages, str(e), params, "error")
        
        return f"Error: {str(e)}", ""


def record_task_history(start_time, end_time, duration, model, input_messages, output, params, status):
    """Record an inference task to the history.
    
    Args:
        start_time (datetime): Task start time
        end_time (datetime): Task end time
        duration (float): Task duration in seconds
        model (str): Model used for inference
        input_messages (list): List of input messages
        output (str): Model output
        params (dict): Parameters used for inference
        status (str): Task status (completed, error)
    """
    # Extract just the user's last message for brevity
    user_input = input_messages[-1]["content"] if input_messages else ""
    
    task = {
        "id": f"task_{int(time.time())}",
        "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": end_time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": round(duration, 2),
        "model": model,
        "input": user_input,
        "output": output[:100] + "..." if len(output) > 100 else output,
        "params": {k: v for k, v in params.items() if k not in ["model", "messages", "stream"]},
        "status": status,
    }
    
    st.session_state.task_history.insert(0, task)  # Add to beginning of list
    
    # Keep history to 100 entries
    if len(st.session_state.task_history) > 100:
        st.session_state.task_history = st.session_state.task_history[:100]


def update_performance_data():
    """Update the performance monitoring data."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    cpu_percent = psutil.cpu_percent()
    memory_percent = psutil.virtual_memory().percent
    disk_percent = psutil.disk_usage('/').percent
    
    st.session_state.performance_data["timestamp"].append(timestamp)
    st.session_state.performance_data["cpu_percent"].append(cpu_percent)
    st.session_state.performance_data["memory_percent"].append(memory_percent)
    st.session_state.performance_data["disk_percent"].append(disk_percent)
    
    # Keep only last 60 data points (1 minute of data)
    if len(st.session_state.performance_data["timestamp"]) > 60:
        for key in st.session_state.performance_data:
            st.session_state.performance_data[key] = st.session_state.performance_data[key][-60:]


# Sidebar - API Settings first
st.sidebar.title("API Settings")
new_api_base = st.sidebar.text_input(
    "API Base URL:", value=st.session_state.api_base_url
)
if new_api_base != st.session_state.api_base_url:
    st.session_state.api_base_url = new_api_base
    st.rerun()

st.sidebar.divider()

# Sidebar - Session Management
st.sidebar.title("Chat Sessions")
if st.sidebar.button("New Session"):
    create_new_chat_session()


# Display all sessions in reverse chronological order
for session_id in sorted(st.session_state.sessions.keys(), reverse=True):
    # Mark the active session with a pinned button
    if session_id == st.session_state.active_session:
        st.sidebar.button(
            f"📍 {session_id}",
            key=session_id,
            type="primary",
            on_click=switch_to_chat_session,
            args=(session_id,),
        )
    else:
        st.sidebar.button(
            f"Session {session_id}",
            key=session_id,
            on_click=switch_to_chat_session,
            args=(session_id,),
        )

# Main interface
st.title("vLLM Chat Assistant")

# Create tabs for different views
chat_tab, params_tab, history_tab, monitor_tab = st.tabs(["Chat", "Parameters", "History", "Monitor"])

# Initialize OpenAI client with API settings
client = OpenAI(api_key=openai_api_key, base_url=st.session_state.api_base_url)

# Get and display current model id
models = client.models.list()
model = models.data[0].id


# --------------------------
# Chat Tab
# --------------------------
with chat_tab:
    st.markdown(f"**Model**: {model}")

    # Initialize first session if none exists
    if st.session_state.current_session is None:
        create_new_chat_session()
        st.session_state.active_session = st.session_state.current_session

    # Update the chat history display section
    for idx, msg in enumerate(st.session_state.messages):
        # Render user messages normally
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.write(msg["content"])
        # Render assistant messages with reasoning above
        else:
            # If reasoning exists for this assistant message, show it above the content
            if idx in st.session_state.show_reasoning:
                with st.expander("💭 Thinking Process", expanded=False):
                    st.markdown(st.session_state.show_reasoning[idx])
            with st.chat_message("assistant"):
                st.write(msg["content"])


    # Setup & Cache reasoning support check
    @st.cache_data(show_spinner=False)
    def server_supports_reasoning():
        """Check if the current model supports reasoning capability.

        Returns:
            bool: True if the model supports reasoning, False otherwise
        """
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hi"}],
            stream=False,
        )
        return hasattr(resp.choices[0].message, "reasoning_content") and bool(
            resp.choices[0].message.reasoning_content
        )


    # Check support
    supports_reasoning = server_supports_reasoning()

    # Add reasoning toggle in sidebar if supported
    reason = False  # Default to False
    if supports_reasoning:
        reason = st.sidebar.checkbox("Enable Reasoning", value=False)
    else:
        st.sidebar.markdown(
            "<span style='color:gray;'>Reasoning unavailable for this model.</span>",
            unsafe_allow_html=True,
        )
        # reason remains False

    # Update the input handling section
    if prompt := st.chat_input("Type your message here..."):
        # Save and display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.sessions[st.session_state.current_session] = (
            st.session_state.messages
        )
        with st.chat_message("user"):
            st.write(prompt)

        # Prepare LLM messages
        msgs = [
            {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
        ]

        # Stream assistant response
        with st.chat_message("assistant"):
            # Placeholders: reasoning above, content below
            reason_ph = st.empty()
            content_ph = st.empty()
            full, think = get_llm_response(msgs, model, reason, content_ph, reason_ph)
            # Determine index for this new assistant message
            message_index = len(st.session_state.messages)
            # Save assistant reply
            st.session_state.messages.append({"role": "assistant", "content": full})
            # Persist reasoning in session state if any
            if reason and think:
                st.session_state.show_reasoning[message_index] = think


# --------------------------
# Parameters Tab
# --------------------------
with params_tab:
    st.header("Inference Parameters")
    
    # Temperature
    temp = st.slider(
        "Temperature",
        min_value=0.0, max_value=2.0, value=st.session_state.inference_params["temperature"],
        step=0.1, help="Controls randomness: Lower values make output more deterministic.")
    
    # Max Tokens
    max_tokens = st.slider(
        "Max Tokens",
        min_value=1, max_value=4096, value=st.session_state.inference_params["max_tokens"],
        help="Maximum number of tokens to generate.")
    
    # Top P
    top_p = st.slider(
        "Top P",
        min_value=0.0, max_value=1.0, value=st.session_state.inference_params["top_p"],
        step=0.1, help="Controls diversity via nucleus sampling.")
    
    # Top K
    top_k = st.slider(
        "Top K",
        min_value=1, max_value=100, value=st.session_state.inference_params["top_k"],
        help="Controls diversity via top-k sampling.")
    
    # Presence Penalty
    presence_penalty = st.slider(
        "Presence Penalty",
        min_value=-2.0, max_value=2.0, value=st.session_state.inference_params["presence_penalty"],
        step=0.1, help="Encourages new topics.")
    
    # Frequency Penalty
    frequency_penalty = st.slider(
        "Frequency Penalty",
        min_value=-2.0, max_value=2.0, value=st.session_state.inference_params["frequency_penalty"],
        step=0.1, help="Reduces repetition.")
    
    # Stop Tokens
    stop_tokens = st.text_input(
        "Stop Tokens",
        value=",".join(st.session_state.inference_params["stop"]),
        help="Comma-separated list of tokens to stop generation at.")
    
    # Update session state when parameters change
    st.session_state.inference_params.update({
        "temperature": temp,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "top_k": top_k,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "stop": [token.strip() for token in stop_tokens.split(",") if token.strip()],
    })
    
    st.divider()
    st.subheader("Current Parameters")
    st.json(st.session_state.inference_params)


# --------------------------
# History Tab
# --------------------------
with history_tab:
    st.header("Inference Task History")
    
    if not st.session_state.task_history:
        st.info("No task history yet.")
    else:
        # Create a dataframe from the task history
        import pandas as pd
        
        # Convert task history to DataFrame
        df = pd.DataFrame(st.session_state.task_history)
        
        # Display the dataframe
        st.dataframe(df, use_container_width=True)
        
        # Add download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download History as CSV",
            data=csv,
            file_name="vllm_task_history.csv",
            mime="text/csv",
        )


# --------------------------
# Monitor Tab
# --------------------------
with monitor_tab:
    st.header("System Performance Monitor")
    
    # Update performance data
    update_performance_data()
    
    # Display metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("CPU Usage", f"{st.session_state.performance_data['cpu_percent'][-1]:.1f}%")
    
    with col2:
        st.metric("Memory Usage", f"{st.session_state.performance_data['memory_percent'][-1]:.1f}%")
    
    with col3:
        st.metric("Disk Usage", f"{st.session_state.performance_data['disk_percent'][-1]:.1f}%")
    
    # Display charts
    st.line_chart(
        {"CPU": st.session_state.performance_data["cpu_percent"],
         "Memory": st.session_state.performance_data["memory_percent"],
         "Disk": st.session_state.performance_data["disk_percent"]},
        x=st.session_state.performance_data["timestamp"],
        use_container_width=True
    )
    
    # Add auto-refresh button
    if st.button("Refresh Now"):
        st.rerun()
    
    # Auto-refresh every 5 seconds
    st.markdown("<small>Auto-refreshes every 5 seconds</small>", unsafe_allow_html=True)
    time.sleep(5)
    st.rerun()
