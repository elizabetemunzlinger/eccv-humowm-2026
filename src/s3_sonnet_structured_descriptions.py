#!/usr/bin/env python
#
# MIT License
#
# Copyright (c) 2026 Elizabete Munzlinger, Lucas Frey Torres Hanson, Mads
# Aqqalu Roager, Ted Vucurevich, Dan Witzner Hansen, and Fabricio Batista
# Narcizo
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

"""This script generates a description of a hand gesture from a sequence of
images using the Claude Sonnet models"""

# Import required libraries.
import anthropic
import base64
import glob
import os

import cv2 as cv
import pandas as pd


def get_claude_sonnet_client() -> anthropic.Anthropic:
    """Get the Claude Sonnet client via Anthropic.

    Returns:
        anthropic.Anthropic: The Claude Sonnet client.
    """
    api_key = os.getenv("CLAUDE_SONNET_API_KEY")
    if api_key is None:
        raise ValueError(
            "API key for Anthropic Claude Sonnet not found in environment variables."
        )

    client = anthropic.Anthropic(
        api_key=api_key
    )

    return client


def describe_hand_gesture(image_paths: list) -> str:
    """
    Uploads a sequence of images to Claude Sonnet models and generates a
    description of the hand gesture.

    Args:
        image_paths (list): List of images file paths.

    Returns:
        str: The summarized description of the hand gesture.
    """

    # Get the Claude Sonnet client.
    client = get_claude_sonnet_client()

    # Prepare the image content for Claude Sonnet.
    content_parts = []

    # Create the Claude Sonnet API prompt.
    system = """
You are a specialist assistant trained to analyze a sequence of images from a video clip and describe systematically the user's hand gestures. Don't describe the meaning of the gesture, indication, or suggestion of use, nor the user's intention. If the user does not perform any gesture, report this. Consider the development of the gesture over the sequence of images, not each image individually.
    """

    # Add the text prompt after the images.
    content_parts.append({
        "type": "text",
        "text": """
Here are sequencial images in which the user performs none, one single, or two combined hand gestures in sequence. Consider two gestures only if they presented consistent differences in hand pose and action. Ignore hand's resting positions. Include hand interactions with specifc body parts as head/face/mouth/nose/ear/eyes/other hand/etc. if they occur. Ignore hand just passing in front of face. Describe concisely the identified hand gestures in a one-sentence, very strictly according to the following structure: A / A '+' A, where 'A' represents the description for a unique gesture, and 'A '+' A' represents the description for two sequential gestures. A = 1',' 2',' 3',' 4', where:
1 -> How many hands [One hand/Two hands];
2 -> Main part/parts of the hand used in the specific gesture [hand/palm/back hand/index finger/thumb finger/all fingers/index and thumb fingers/etc.], hand pose/position/shape [open/close/point/extend/pinch/stack/touch/draw/curve/etc.], and facing direction [up/down/in/out/front/up/dow/left/right/forward/etc.];
3 -> Main gesture's action/movement/positioning [raised/moving/going/opening/closing/rotating/turning/holding/pressing/spreading/swiping/pointing/waving/shaking/clapping/etc.], and the action/movement/direction [away/upwards/downwards/inwards/outwards/forwards/leftwards/rightwards/apart/together/etc.];
4 -> How the gesture is perfomed for the user: a dynamic gesture preformed once; a dynamic gestureperformed repeatedly; a static gesture with stationary hand position with small variances in hand pose or position [once/repeatedly/stationary].

Please analyze the following sequence of images and describe the hand gestures using the specified format without any title or introduction.
        """
    })
    
    # Add each image to the content.
    for img_path in image_paths:
        content_parts.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": encode_image(img_path)
            }
        })

    # Create the message with system prompt and user content.
    response = client.messages.create(
        model="claude-3-7-sonnet-20250219",
        max_tokens=200,
        temperature=0,
        system=system,
        messages=[
            {
                "role": "user",
                "content": content_parts
            }
        ]
    )

    # Extract the response content.
    return response.content[0].text


def encode_image(image_path: str) -> str:
    """
    Encodes an image file to a base64 string.
    
    Args:
        image_path (str): The path to the image file.
    
    Returns:
        str: Base64 encoded string of the image.
    """

    # Read and resize the image file.
    image = cv.imread(image_path)
    resized_image = cv.resize(image, (0, 0), fx=0.25, fy=0.25)

    # Encode the image as JPEG.
    success, buffer = cv.imencode(".jpg", resized_image)
    if not success:
        raise ValueError("Failed to encode image to JPEG format.")

    # Convert the encoded image to Base64.
    return base64.b64encode(buffer).decode("utf-8")


if __name__ == "__main__":

    # Define the file path and column names.
    file_path = os.path.join(
        os.path.dirname(__file__),
        f"../data/descriptions/d4_sonnet_structured_descriptions.csv"
    )

    columns = [ f"c{i}_description" for i in range(1, 9) ]
    columns.insert(0, "id_video")  # Add "id_video" as the first column.

    # Load the existing annotations or create a new DataFrame.
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    else:
        df = pd.DataFrame(columns=columns).astype(str)

    # Create a list of all the folders in the images directory.
    image_folder = os.path.join(
        os.path.dirname(__file__),
        "../dataset/images/"
    )

    folders = [ f.path for f in os.scandir(image_folder) if f.is_dir() ]
    folders = []
    for root, dirs, _ in os.walk(image_folder):
        for d in dirs:
            folders.append(os.path.join(root, d))
    folders = sorted(folders)

    # Process each folder in the list.
    for folder in folders:

        # Get the list of image files in the current folder.
        filenames = sorted(glob.glob(os.path.join(folder, "*.[pj][np]g")))

        # Skip the folder if there are no image files.
        if not filenames:
            continue

        # Extract the "id_video" and "description ID" from the folder path.
        id_video = folder.split("/")[-2]
        id_description = folder.split("/")[-1]

        # Ensure the id_video exists in the DataFrame.
        if id_video not in df["id_video"].values:
            df = pd.concat([
                df, pd.DataFrame({ "id_video": [id_video] })
            ], ignore_index=True)

        # Check if the folder has not already been annotated.
        DESCRIPTION_COL = f"{id_description}_description"
        print(f"Processing {id_video} / description {id_description}...")

        if df.loc[df["id_video"] == id_video, DESCRIPTION_COL].isna().all():

            # Get the sample files from the list of image files.
            try:

                # Limit the number of files to 50 for faster processing.
                if len(filenames) > 50:
                    SAMPLE_SIZE = 50
                    file_count = len(filenames)

                    indices = []
                    for i in range(SAMPLE_SIZE):
                        indices.append(
                            int((file_count - 1) * i / (SAMPLE_SIZE - 1)))

                    filenames = [ filenames[i] for i in indices ]
                    filenames.sort()

                # Generate the description of the hand gesture.
                result = describe_hand_gesture(filenames)

            # Handle the case where the content is blocked.
            except RuntimeError as e:
                print(f"Exception Error: {str(e)}.")
                continue

            # Add the result to the corresponding row and column in the
            # DataFrame.
            df.loc[df["id_video"] == id_video, DESCRIPTION_COL] = result

            # Save the updated DataFrame to the CSV file.
            df.to_csv(file_path, index=False)

    # Order the DataFrame by "id_video".
    df = df.sort_values(by="id_video").reset_index(drop=True)

    # Save the ordered DataFrame to the CSV file.
    df.to_csv(file_path, index=False)
