import socket, sys, time
dns = sys.argv[1]
places = (("potato-leaf-api", 80), ("kubernetes.default.svc", 443), ("kubernetes.default.svc.cluster.local", 443))
places += ((dns, 53), (dns, 9153), ("potato-leaf-app", 80), ("1.1.1.1", 443))
for name, port in places:
    t = time.time()
    try:
        socket.gethostbyname(name)
        socket.create_connection((name, port), 3)
        r = "OPEN"
    except OSError as e:
        r = repr(e)
    print(f"{name}:{port} {r} {time.time()-t:.1f}s", flush=True)
