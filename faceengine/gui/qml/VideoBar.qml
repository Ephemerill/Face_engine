import QtQuick
import QtQuick.Controls.Basic
import "."

// Transport for an imported video: play / pause, scrubber (playback holds while you drag), times.
Rectangle {
    id: bar
    readonly property var v: backend.video
    height: 44
    radius: 12
    color: Theme.group
    border.width: 0.5
    border.color: Theme.separator

    function fmt(s) {
        s = Math.max(0, Math.floor(s || 0))
        var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60
        var mm = (h > 0 && m < 10 ? "0" : "") + m
        return (h > 0 ? h + ":" : "") + mm + ":" + (sec < 10 ? "0" : "") + sec
    }

    Row {
        id: leftGroup
        anchors.left: parent.left
        anchors.leftMargin: 8
        anchors.verticalCenter: parent.verticalCenter
        spacing: 2
        MacButton {
            kind: "plain"
            icon: bar.v.ended ? "replay" : (bar.v.paused ? "play" : "pause")
            enabled: !bar.v.warming
            opacity: enabled ? 1 : 0.4
            onClicked: backend.videoToggle()
        }
        Text {
            anchors.verticalCenter: parent.verticalCenter
            leftPadding: 4
            text: bar.fmt(scrub.pressed ? scrub.value : (bar.v.ended && bar.v.dur > 0 ? bar.v.dur : bar.v.pos))
            font.family: Theme.font; font.pixelSize: 12; font.features: { "tnum": 1 }
            color: Theme.text
        }
    }

    Slider {
        id: scrub
        anchors.left: leftGroup.right
        anchors.leftMargin: 10
        anchors.right: rightGroup.left
        anchors.rightMargin: 10
        anchors.verticalCenter: parent.verticalCenter
        from: 0
        to: Math.max(0.01, bar.v.dur || 0)
        enabled: (bar.v.dur || 0) > 0 && !bar.v.warming
        opacity: enabled ? 1 : 0.4
        live: true
        Binding on value { when: !scrub.pressed; value: bar.v.pos || 0; restoreMode: Binding.RestoreNone }
        onPressedChanged: {
            if (pressed) backend.videoScrubStart()
            else backend.videoScrubEnd(value)
        }
        onMoved: backend.videoSeek(value)
        background: Rectangle {
            x: scrub.leftPadding
            y: scrub.topPadding + scrub.availableHeight / 2 - height / 2
            width: scrub.availableWidth
            height: 4
            radius: 2
            color: Theme.separator
            Rectangle {
                width: scrub.visualPosition * parent.width
                height: parent.height
                radius: 2
                color: Theme.accent
            }
        }
        handle: Rectangle {
            x: scrub.leftPadding + scrub.visualPosition * (scrub.availableWidth - width)
            y: scrub.topPadding + scrub.availableHeight / 2 - height / 2
            width: 14; height: 14; radius: 7
            color: "white"
            border.width: 0.5
            border.color: "#40000000"
            scale: scrub.pressed ? 1.15 : 1
            Behavior on scale { NumberAnimation { duration: 90 } }
        }
    }

    Row {
        id: rightGroup
        anchors.right: parent.right
        anchors.rightMargin: 14
        anchors.verticalCenter: parent.verticalCenter
        spacing: 10
        Text {
            anchors.verticalCenter: parent.verticalCenter
            text: (bar.v.dur || 0) > 0 ? bar.fmt(bar.v.dur) : "--:--"
            font.family: Theme.font; font.pixelSize: 12; font.features: { "tnum": 1 }
            color: Theme.secondary
        }
        Text {
            anchors.verticalCenter: parent.verticalCenter
            width: Math.max(0, Math.min(implicitWidth, 220, bar.width - 400))
            visible: width > 40
            elide: Text.ElideMiddle
            text: bar.v.name || ""
            font.family: Theme.font; font.pixelSize: 12; font.weight: Font.Medium
            color: Theme.secondary
        }
    }
}
