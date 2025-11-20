import streamlit as st 
from phi.agent import Agent
from phi.model.google import Gemini
from phi.tools.duckduckgo import DuckDuckGo
from google.generativeai import upload_file, get_file
import google.generativeai as genai
import time
from pathlib import Path
import tempfile
from dotenv import load_dotenv
import os

def main():
    # Page configuration
    st.set_page_config(
        page_title="AI Assisted Health Diagnostics",
    )

    st.title("AI Assisted Health Diagnostics")
    st.write("""
             This app reviews a patient's video in which they describe their symptoms or medical concerns.
             It then generates a clear and structured summary to support healthcare professionals in understanding the patient's condition more quickly and making informed decisions.
             """)

    # Input API key through Streamlit UI
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    # Configure the API key
    genai.configure(api_key=api_key)

    @st.cache_resource
    def initialize_agent():
        return Agent(
            name="Video AI Summarizer",
            model=Gemini(id="gemini-2.0-flash"),
            tools=[DuckDuckGo()],
            markdown=True,
        )

    # Initialize the agent
    try:
        multimodal_Agent = initialize_agent()
    except Exception as error:
        st.error("Failed to initialize the AI agent. Please check your API Key.")
        st.stop()

    # File uploader
    video_file = st.sidebar.file_uploader(
        "Upload a Video File:", type=['mp4', 'mov', 'avi'], help="Upload a Video File"
    )

    if video_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_video:
            temp_video.write(video_file.read())
            video_path = temp_video.name

        st.video(video_path, format="video/mp4", start_time=0)

        user_query = st.text_area(
            "What information would you like to extract from the patient's video?",
            placeholder="For example: key symptoms, duration, severity, patient’s emotional state, or any concerning signs mentioned.",
            help="Please describe the type of clinical information you want to summarize from the patient’s symptom explanation"
        )

        if st.button("Analyse Video", key="analyze_video_button"):
            if not user_query:
                st.warning("Please enter a question or insight to analyze the video.")
            else:
                try:
                    with st.spinner("Processing video and gathering insights..."):
                        # Upload and process video file
                        processed_video = upload_file(video_path)
                        while processed_video.state.name == "PROCESSING":
                            time.sleep(1)
                            processed_video = get_file(processed_video.name)

                        # Prompt generation for analysis
                        analysis_prompt = (
                            f"""
                                You are an AI medical intake assistant.
                                Your job is to analyze a patient's video where they describe their symptoms or illness.
                                Goals:
                                    1. Understand what the patient is trying to communicate.
                                    2. Extract all medically relevant information in simple, non-technical language.
                                    3. Present the summary in a format that helps a doctor quickly review the case.
                                    4. Highlight any urgent or concerning symptoms in a safe and responsible manner.
                                    5. Do NOT diagnose or prescribe — only summarize and flag observations.

                                    When creating the output, ALWAYS use this structure:

                                    **1. Patient’s Main Complaint (Simple Summary)**
                                    - What the patient says they are experiencing.

                                    **2. Key Symptoms Mentioned**
                                    - Symptom
                                    - Duration
                                    - Severity (if mentioned)
                                    - Triggering or relieving factors

                                    **3. Patient’s Emotional State**
                                    (e.g., anxious, in pain, worried, calm)

                                    **4. Possible Clinical Red Flags**
                                    - Only if heard in the video
                                    - Explain in very simple words

                                    **5. Suggested Next Steps for the Doctor**
                                    - Short bullet points
                                    - No diagnosis

                                    Now answer the user's specific request below:
                                    """
                        )

                        # AI agent processing
                        response = multimodal_Agent.run(analysis_prompt, videos=[processed_video])

                    # Display the result
                    st.subheader("Analysis Result")
                    st.markdown(response.content)

                except Exception as error:
                    error_message = str(error)
                    if "API_KEY_INVALID" in error_message:
                        st.error("The provided API key is invalid. Please check and enter a valid key.")
                    else:
                        st.error("An unexpected error occurred during analysis. Please try again later.")
                        st.write(error)
                finally:
                    # Clean up temporary video file
                    Path(video_path).unlink(missing_ok=True)
    else:
        st.info("Please upload a video file to proceed.")

# Run the app
if __name__ == "__main__":
    main()
