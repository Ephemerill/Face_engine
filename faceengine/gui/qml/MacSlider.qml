import QtQuick
import QtQuick.Effects
import "."

// A stepped slider (macOS style): `count` positions, `index` is the current one. `moving(i)` fires while
// dragging (for a live label), `picked(i)` once on release or click (commit the setting there, not per move).
Item {
    id: sl
    property int count: 5
    property int index: 0
    signal moving(int index)
    signal picked(int index)
    implicitWidth: 200
    implicitHeight: 22
    opacity: enabled ? 1 : 0.45

    property int _shown: index                 // the knob position while dragging, else the committed index
    onIndexChanged: if (!ma.pressed) _shown = index
    readonly property real _span: width - knob.width
    function _posOf(i) { return count > 1 ? i / (count - 1) * _span : 0 }
    function _idxAt(x) {
        var f = Math.max(0, Math.min(1, (x - knob.width / 2) / Math.max(1, _span)))
        return Math.round(f * (count - 1))
    }

    Rectangle {                                // track
        anchors.verticalCenter: parent.verticalCenter
        x: knob.width / 2
        width: sl._span
        height: 4
        radius: 2
        color: Theme.switchOff
        Rectangle {                            // filled part
            width: sl._posOf(sl._shown)
            height: parent.height
            radius: 2
            color: Theme.accent
        }
    }
    Repeater {                                 // step ticks
        model: sl.count
        delegate: Rectangle {
            x: sl._posOf(index) + knob.width / 2 - 1
            anchors.verticalCenter: sl.verticalCenter
            width: 2; height: 8; radius: 1
            color: index <= sl._shown ? Theme.accent : Theme.switchOff
        }
    }
    RectangularShadow {
        anchors.fill: knob
        radius: knob.radius
        blur: 4
        offset.y: 1
        color: "#40000000"
    }
    Rectangle {
        id: knob
        width: 20; height: 20; radius: 10
        anchors.verticalCenter: parent.verticalCenter
        x: sl._posOf(sl._shown)
        color: "white"
        border.width: 0.5
        border.color: Theme.hairline
        Behavior on x { enabled: !ma.pressed; NumberAnimation { duration: 140; easing.type: Easing.OutCubic } }
    }
    MouseArea {
        id: ma
        anchors.fill: parent
        anchors.margins: -6
        enabled: sl.enabled
        cursorShape: Qt.PointingHandCursor
        function upd(m) {
            var i = sl._idxAt(m.x - 6)
            if (i !== sl._shown) { sl._shown = i; sl.moving(i) }
        }
        onPressed: (m) => upd(m)
        onPositionChanged: (m) => { if (pressed) upd(m) }
        onReleased: { if (sl._shown !== sl.index) sl.picked(sl._shown) }
        onCanceled: sl._shown = sl.index
    }
    Keys.onLeftPressed: if (enabled && index > 0) picked(index - 1)
    Keys.onRightPressed: if (enabled && index < count - 1) picked(index + 1)
}
