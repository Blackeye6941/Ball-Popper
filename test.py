import socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("127.0.0.1", 5055))

while True:
    data = sock.recv(1024)
    print(f"Coords = ",data.decode())


