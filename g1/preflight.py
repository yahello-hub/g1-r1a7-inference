def run_preflight(
    network_interface: str,
    server_address: str,
    image_port: int,
    require_odometry: bool = False,
) -> None:
    """Verify both live inputs without constructing any command publisher."""
    import threading

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from act_base import ImageStream, LowStateReader

    print(f"[Preflight] DDS interface: {network_interface}")
    ChannelFactoryInitialize(0, network_interface)
    lowstate = LowStateReader()
    odom_received = threading.Event()
    odom_sub = None
    if require_odometry:
        odom_sub = ChannelSubscriber("rt/odommodestate", SportModeState_)
        odom_sub.Init(lambda _msg: odom_received.set(), 10)
    images = ImageStream(server_address, image_port)
    try:
        lowstate_ok = lowstate.wait_for_data(5.0)
        odom_ok = odom_received.wait(5.0) if require_odometry else True
        image_ok = images.wait_for_data(10.0)
        print(f"[Preflight] rt/lowstate: {'OK' if lowstate_ok else 'TIMEOUT'}")
        if require_odometry:
            print(f"[Preflight] rt/odommodestate: {'OK' if odom_ok else 'TIMEOUT'}")
        print(f"[Preflight] image {server_address}:{image_port}: {'OK' if image_ok else 'TIMEOUT'}")
        if not lowstate_ok or not odom_ok or not image_ok:
            raise SystemExit(2)
        print("[Preflight] PASS (read-only; no command writers were created)")
    finally:
        images.shutdown()
