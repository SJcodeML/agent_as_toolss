import os 
import chainlit as cl 
from dotenv import load_dotenv
from agents import Agent , Runner , AsyncOpenAI , OpenAIChatCompletionsModel , RunConfig , RunContextWrapper
from typing import cast


load_dotenv()


def setup_config():

    external_client = AsyncOpenAI(
        api_key = os.getenv("gemini_api_key"),
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    model = OpenAIChatCompletionsModel(
        model = "gemini-2.0-flash",
        openai_client = external_client
    )

   
    config = RunConfig(
        model = model ,
        model_provider = external_client ,
        tracing_disabled = True
    )

    spanish_agent = Agent (
        name="spanish_agent",
        instructions="You translate the user's message to Spanish",
        handoff_description="An english to spanish translator",
        model=model

    )

    french_agent = Agent(
         name = "french agent",
        instructions = "You translate the user's message to french",
        handoff_description = "An english to french translator", 
        model = model

    )

    italian_agent = Agent (
         name = "Italian agent",
        instructions = "You translate the user's message to Spanish",
        handoff_description = "An english to italian translator", 
        model = model

    ) 


    triage_agent = Agent(
         name = "",
        instructions = "",
        tools = [
            spanish_agent.as_tools(
                tool_name= "",
                tool_description = ""
            ),
            french_agent.as_tools(
                tool_name="",
                tool_description= ""

            ),
            italian_agent.as_tools(
                tool_name = "",
                tool_description = ""
            )
        ],
        model = model
    )


    return triage_agent, config



@cl.on_chat_start
async def start ():
    triage_agent , config = setup_config()
    cl.user_session.set("triage_agent" , triage_agent)
    cl.user_session.set("config" , config)
    cl.user_session.set("history" , [])
    await cl.Message(content = "Welcome to the panaversity AI assistant !")


@cl.on_message
async def main (message :cl.Message ):
    """Process incoming messages and generate responses """
    msg=cl.Message(content = "Thinking .......")
    await msg.send()


    triage_agent = cast (Agent , cl.user_session.get("triage_agent"))
    config = cast (RunConfig , cl.user_session.get("config"))

    history = cl.user_session.get("chat_history") or []


    history.append({"role" : "user" , "content" : message.content})

    

    result = await Runner.run(triage_agent , history , run_config=config )
 
    response_content = result.final_output

    # update the thinking message with the actual response

    msg.content = response_content
    await msg.update()


    history.append({"role" : "assistant" , "content" : response_content})

    cl.user_session.set("chat_history" , history)

    print(f"History : {history}")