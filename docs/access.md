# Accessing a model server

`slurm/serve_vllm.sbatch` binds the server to `127.0.0.1` on the compute node,
so it is not reachable from the network. Users connect through an SSH tunnel
that runs under their own cluster account.

1. Find the node of the job

   ```bash
   squeue -u $USER -n llm-serve -o "%.10i %.12N"
   ```

2. Open a tunnel from your laptop (replace `gpu-node-07` and `login.cluster`)

   ```bash
   ssh -N -L 8000:localhost:8000 -J you@login.cluster you@gpu-node-07
   ```

3. Use the API like any OpenAI-compatible endpoint

   ```python
   from openai import OpenAI
   client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
   r = client.chat.completions.create(
       model="Qwen/Qwen2.5-7B-Instruct-AWQ",
       messages=[{"role": "user", "content": "Explain Slurm job arrays briefly."}],
   )
   print(r.choices[0].message.content)
   ```

A web chat front end such as Open WebUI can point at the same tunnel
(`OPENAI_API_BASE_URL=http://localhost:8000/v1`). For a permanent multi-user
service, put an authenticating reverse proxy in front of the node instead of
tunnels, and connect it to the university's single sign-on.
