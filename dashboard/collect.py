"""Read-only SSH collector; credentials stay in a Windows DPAPI credential file."""
import argparse
import subprocess
import sys
import paramiko


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--user', default='root')
    p.add_argument('--credential-file', required=True)
    p.add_argument('--known-hosts', required=True)
    p.add_argument('--command', required=True)
    a = p.parse_args()
    quoted = a.credential_file.replace("'", "''")
    cmd = f"$c = Import-Clixml -LiteralPath '{quoted}'; $c.GetNetworkCredential().Password"
    password = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', cmd],
                              capture_output=True, text=True, check=True).stdout.rstrip('\r\n')
    client = paramiko.SSHClient()
    client.load_host_keys(a.known_hosts)
    client.connect(a.host, port=a.port, username=a.user, password=password, timeout=20,
                   allow_agent=False, look_for_keys=False)
    try:
        _, output, error = client.exec_command(a.command, timeout=90)
        data, err = output.read(), error.read()
        if output.channel.recv_exit_status() != 0:
            raise RuntimeError(err.decode('utf-8', errors='replace'))
        sys.stdout.buffer.write(data)
    finally:
        client.close()


if __name__ == '__main__':
    main()
