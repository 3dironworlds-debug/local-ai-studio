"""v1.5: acceleration launch options, automatic CPU+GPU offload, safe fallback."""
import pytest
from backend import performance, model_manager

CAP = {'help': '''--n-gpu-layers N  either an exact number, auto or all
--fit [on|off]
--fit-target MiB0
--flash-attn [on|off|auto]
--cache-type-k TYPE  f16, q8_0, q4_0
--cache-type-v TYPE  f16, q8_0, q4_0
--ubatch-size N
--batch-size N
''','devices':'CUDA0: NVIDIA RTX 3060','cuda':True,'cpu_only':False}

def test_hybrid_offloading_selects_auto_and_memory_saving_kv():
    cmd=performance.build_gguf_args('llama-server.exe','some model.gguf',32768,'auto','balanced','q8_0',capability=CAP)
    assert cmd[cmd.index('--n-gpu-layers')+1]=='auto'
    assert cmd[cmd.index('--fit')+1]=='on'
    assert cmd[cmd.index('--fit-target')+1]=='1536'
    assert cmd[cmd.index('--flash-attn')+1]=='auto'
    assert cmd[cmd.index('--cache-type-k')+1]=='q8_0'
    assert cmd[cmd.index('--cache-type-v')+1]=='q8_0'
    assert cmd[cmd.index('--ubatch-size')+1]=='128'
    assert cmd[cmd.index('--port')+1]=='8080'


def test_old_binary_uses_known_integer_layers_and_avoids_unsupported_flags():
    cmd=performance.build_gguf_args('llama-server.exe','model.gguf',8192,capability={'help':'','devices':''})
    assert cmd[cmd.index('--n-gpu-layers')+1]=='16'
    assert '--flash-attn' not in cmd
    assert '--cache-type-k' not in cmd
    assert '--fit' not in cmd


def test_cpu_only_mode_does_not_enable_gpu_layers():
    cmd=performance.build_gguf_args('llama-server.exe','model.gguf',4096,0,'low_memory','f16',capability=CAP)
    assert cmd[cmd.index('--n-gpu-layers')+1]=='0'
    assert '--cache-type-k' not in cmd
    assert cmd[cmd.index('--ubatch-size')+1]=='64'


def test_gpu_status_distinguishes_cuda_and_unverified():
    assert 'verified' in performance.acceleration_message(CAP,True)
    assert 'CPU-only' in performance.acceleration_message({'cuda':False,'cpu_only':True},True)
    assert 'not verified' in performance.acceleration_message({'cuda':False,'cpu_only':False},True)

@pytest.mark.parametrize('profile,cache,gpu', [('turbo','q8_0','auto'),('balanced','q2_0','auto'),('fast','f16',201),('fast','f16',-1)])
def test_invalid_runtime_settings_rejected(profile,cache,gpu):
    with pytest.raises(ValueError):performance.build_gguf_args('llama-server.exe','file.gguf',8192,gpu,profile,cache,capability=CAP)


def test_cuda_installer_is_isolated():
    from pathlib import Path
    root=Path(__file__).resolve().parent.parent
    bat=(root/'INSTALL_CUDA_ACCELERATION.bat').read_text('utf-8')
    assert 'torch==2.10.0' in bat
    assert 'cu128' in bat
    assert '.venv-hf' in bat
    assert 'pip install -r requirements_hf.txt' in bat
    assert 'torch.cuda.is_available()' in bat


def test_greeting_streams_without_tool_schema(monkeypatch):
    from backend import agent,store
    cid=store.new_chat()
    monkeypatch.setattr(agent,'status',lambda:{'connected':True,'model':'dummy','context':32768})
    monkeypatch.setattr(agent,'count_text',lambda text:(3,'tokenize'))
    seen=[]
    def stream(payload):
        seen.append(payload)
        yield 'delta',{'text':'سلام! '}
        yield 'delta',{'text':'خوش آمدید.'}
        yield 'inference_end',{'text':'سلام! خوش آمدید.','tool_calls':[],
            'usage':{'prompt_tokens':100,'completion_tokens':11}}
    monkeypatch.setattr(agent,'_inference_stream',stream)
    events=list(agent.chat(cid,'سلام',[],mode='balanced'))
    assert len(seen)==1
    assert seen[0]['tools']==[]
    assert seen[0]['tool_choice']=='none'
    assert sum('event: delta' in item for item in events)==2
    assert 'estimated_tokens_per_second' in ''.join(events)
